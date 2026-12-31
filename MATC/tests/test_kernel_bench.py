import json
import random

import pytest
import torch
from test_speed import tiny

from run import arguments
from scripts.v7 import fast_fit, kernel_bench, speed
from scripts.v7.data import SEQUENCES
from scripts.v7.fit_plan import KERNELS, layout, plan, saved_layers
from scripts.v7.tickets import SparseAdam, groups


def test_joint_padding():
    q = [900, 20, 900, 20]
    a = [50, 51, 52, 53]
    before = plan(q, a, 2, 2048, True)
    after = plan(q, a, 2, 2048, True, True)
    assert layout(after, q, a) < layout(before, q, a)
    rng = random.Random(42)
    for _ in range(25):
        q = [rng.randint(128, 1200) for i in range(128)]
        a = [rng.randint(1, 2048) for i in range(128)]
        before = plan(q, a, 8, 8192, True)
        after = plan(q, a, 8, 8192, True, True)
        assert sorted(i for chunk in after for i in chunk) == list(range(128))
        assert len(after) <= len(before) and layout(after, q, a) <= layout(before, q, a)
        assert all(len(c) <= 8 and layout([c], q, a) <= 8192 for c in after)


def setup_model():
    p = tiny(True)
    p.a.micro_tokens = 8192
    branch = [g for side in groups(p.model) for g in side]
    opt = SparseAdam(p.model, branch, {g.group_id: [1, 4, 7] for g in branch}, lr=5e-6)
    rows = [{"task": "Puzzle", "a": "A", "id": i} for i in range(2)]
    batch, _ = p.rollout(rows)
    p.backward(batch)
    opt.step()
    return p, opt, batch


@pytest.mark.parametrize("kernel", [*KERNELS, "prefix"])
def test_match_selected_and_adam(kernel, monkeypatch):
    p, opt, batch = setup_model()
    p.backward(batch)
    ref = kernel_bench.snapshot(opt)
    if kernel != "prefix":

        def forbidden(*args):
            raise AssertionError("Shared prefix used outside diagnostic")

        monkeypatch.setattr(fast_fit, "Prefix", forbidden)
    stats = fast_fit.backward(p, batch, opt, kernel=kernel)
    assert bool(opt.sliced) == ("sparse" in KERNELS.get(kernel, ()))
    checks = kernel_bench.compare(ref, kernel_bench.snapshot(opt))
    assert set(checks) == {"text_grad", "vision_grad", "text_adam", "vision_adam"}
    assert kernel_bench.passes(checks)
    if stats:
        assert bool(stats["retained_layer_tokens"]) == ("checkpoint" in KERNELS[kernel])
    assert all(
        layer.gradient_checkpointing for layer in p.model.model.language_model.layers
    )
    initial = opt.master()
    opt.step()
    for side in ("text", "vision"):
        delta = torch.cat(
            [
                (w.detach().cpu() - initial[s.name]).flatten()
                for s, _, _, w in opt.entries
                if (".language_model." in s.name) == (side == "text")
            ]
        )
        torch.testing.assert_close(delta, ref[side + "_adam"], atol=5e-8, rtol=1e-4)


def test_failure_restores_state(monkeypatch):
    p, opt, batch = setup_model()
    layers = p.model.model.language_model.layers
    assert saved_layers(8192, 36, False) < saved_layers(8192, 36, True) < 36

    original = p.logp

    def fail(*args, **kwargs):
        if args[0] is p.ref:
            return original(*args, **kwargs)
        assert not layers[-1].gradient_checkpointing
        raise torch.cuda.OutOfMemoryError

    patch_cuda(monkeypatch)
    monkeypatch.setattr(p, "logp", fail)
    assert kernel_bench.measure(p, batch, opt, "combined") == ({"oom": True}, None)
    assert all(layer.gradient_checkpointing for layer in layers)
    assert not opt.sliced and all(
        "forward" not in vars(layer.mlp.gate_proj) for layer in layers
    )


def patch_cuda(monkeypatch):
    for name in [
        "synchronize",
        "reset_peak_memory_stats",
        "max_memory_allocated",
        "empty_cache",
    ]:
        monkeypatch.setattr(torch.cuda, name, lambda: 0)


def test_bench(tmp_path, monkeypatch):
    p = tiny(True)
    patch_cuda(monkeypatch)
    flags = [
        "speed",
        "--engine",
        "vllm",
        "--short-mrcl",
        "--fast-rollout",
        "--speed-tasks",
        *SEQUENCES["mrcl"],
        "--timed-steps",
        "1",
        "--kernel-report",
        str(tmp_path / "report.json"),
        "--batch",
        "2",
        "--group",
        "2",
    ]
    p.a = arguments(flags)
    with pytest.raises(SystemExit):
        arguments(flags + ["--fast-fit"])
    with pytest.raises(SystemExit):
        arguments(flags + ["--fit-kernel", "sparse"])
    monkeypatch.setattr(
        kernel_bench,
        "representative",
        lambda gs: {g.group_id: [1, 2] for side in gs for g in side},
    )
    weights = {k: v.detach().clone() for k, v in p.model.named_parameters()}
    rows = [{"task": "Puzzle", "a": "A", "id": i} for i in range(4)]
    speed.benchmark(p, {task: {"fit": rows} for task in p.a.speed_tasks}, None)
    report = json.loads(p.a.kernel_report.read_text())
    assert report["complete"] and report["reference_stable"] and not report["rejected"]
    assert set(report["profiles"]) == set(KERNELS)
    assert report["recommended_kernel"] != "prefix"
    assert "prefix" in report["records"]["Navigation"][0]
    assert p.completions == 40
    assert all(torch.equal(w, weights[k]) for k, w in p.model.named_parameters())


def test_screen_is_conservative():
    assert not kernel_bench.passes({"grad": None})
    assert not kernel_bench.passes({"grad": {"cosine": 0.999, "relative_l2": 0.01}})
    records = {
        task: [
            {
                "standard": {"backward_ref_s": 53},
                "repeat": {"backward_ref_s": 52},
                "sparse": {"backward_ref_s": 40},
                "rollout_s": 33,
                "optimizer_s": 0.05,
            }
        ]
        for task in SEQUENCES["mrcl"]
    }
    r = kernel_bench.summary(records, ["standard", "sparse"])
    assert r["recommended_kernel"] == "sparse" and r["steps_15h"] < 504
    assert not r["profiles"]["sparse"]["fits_504"]


def test_reordered_padding_with_different_prompts_and_nonzero_kl():
    p, opt, _ = setup_model()
    encode = p.encoded

    def variable(row):
        data = encode(row)
        if row["id"] % 2:
            extra = torch.full((1, 9), 21)
            data["input_ids"] = torch.cat([data["input_ids"], extra], dim=1)
            data["attention_mask"] = torch.cat(
                [data["attention_mask"], torch.ones_like(extra)], dim=1
            )
        return data

    p.encoded = variable
    rows = [{"id": i} for i in range(4) for _ in range(2)]
    answers = [torch.arange(30, 30 + n) for n in (1, 5, 2, 6, 3, 7, 4, 8)]
    batch = (
        rows,
        answers,
        torch.tensor([1.0, -1.0] * 4),
        2 * sum(map(len, answers)),
        None,
    )
    pads = kernel_bench.padding_stats(p, batch)
    assert pads["tight"]["positions"] < pads["original"]["positions"]
    with torch.no_grad():
        p.ref.lm_head.weight.mul_(1.4)
    p.backward(batch)
    before = kernel_bench.snapshot(opt)
    fast_fit.backward(p, batch, opt, kernel="combined")
    assert kernel_bench.passes(kernel_bench.compare(before, kernel_bench.snapshot(opt)))

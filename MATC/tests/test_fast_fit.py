import pytest
import torch
from test_speed import tiny

from scripts.v7 import fast_fit
from scripts.v7.tickets import SparseAdam, groups


@pytest.mark.parametrize("side", ["both", "text", "vision"])
@pytest.mark.parametrize("micro", [1, 2])
def test_full_gradient_and_step(side, micro):
    p = tiny(True)
    p.a.fast_fit = True
    p.a.micro_tokens = 8192
    p.a.micro_batch = micro
    text, vision = groups(p.model)
    branch = {"both": text + vision, "vision": vision, "text": text}[side]
    mask = {g.group_id: [1, 3, 7] for g in branch}
    rows = [{"id": i, "task": "Puzzle", "a": "A"} for i in range(2)]
    opt = SparseAdam(p.model, branch, mask)
    initial = opt.master()
    with torch.no_grad():
        p.ref.lm_head.weight.mul_(1.3)
    batch, _ = p.rollout(rows)
    p.backward(batch)
    expected = [opt.selected(s, w, i).clone() for s, w, i, _ in opt.entries]
    opt.step()
    dense = opt.master()
    opt = SparseAdam(p.model, branch, mask, initial)
    opt.apply()
    fast_fit.backward(p, batch, opt)
    assert bool(opt.sliced) == (side != "vision")
    for (s, w, i, _), grad in zip(opt.entries, expected):
        torch.testing.assert_close(opt.selected(s, w, i), grad, atol=1e-6, rtol=2e-4)
        if s.name in opt.sliced:
            assert w.grad is None
            assert "forward" not in vars(
                p.model.get_submodule(s.name.removesuffix(".weight"))
            )
    assert p.model.training
    opt.step()
    assert not opt.sliced
    for k, v in opt.master().items():
        torch.testing.assert_close(v, dense[k], atol=1e-7, rtol=1e-5)


def test_shared_prefix_g8_variable_lengths_and_kl():
    from scripts.v7.speed import compare_grads, gradients

    p = tiny(True)
    p.a.group = 8
    p.a.micro_batch = 8
    p.a.micro_tokens = 128
    p.a.fast_fit = True
    text, vision = groups(p.model)
    branch = text + vision
    opt = SparseAdam(p.model, branch, {g.group_id: [0, 5, 7] for g in branch})
    rows = [{"id": 1}] * 8
    answers = [torch.arange(30, 30 + n) for n in [9, 8, 1, 24, 10, 12, 23, 17]]
    lengths = sum(map(len, answers))
    # Include an external rank in the denominator, all advantages zero:
    # a missing KL term or local normalization must fail the comparison.
    batch = rows, answers, torch.zeros(8), lengths * 2, None
    with torch.no_grad():
        p.ref.lm_head.weight.mul_(2)
    p.backward(batch)
    old = gradients(opt)
    assert all(x.norm() > 0 for x in old.values())
    fast_fit.backward(p, batch, opt)
    for stat in compare_grads(opt, old).values():
        assert stat["cosine"] > 0.99999 and stat["relative_l2"] < 0.001


def test_auto_budget_and_fallback():
    from run import arguments, schedule
    from scripts.v7.data import SEQUENCES
    from scripts.v7.speed import choose_budget

    pairs = {
        name: {
            "fast_s": 70,
            "standard_s": 85,
            "gradients": {
                s: {"cosine": 0.9999, "relative_l2": 0.01} for s in ["text", "vision"]
            },
        }
        for name in SEQUENCES["mrcl"]
    }
    budget = choose_budget(pairs, 52200)
    assert budget["fast_fit"] and budget["short_steps"] == 350
    a = arguments(
        [
            "speed",
            "--engine",
            "vllm",
            "--short-mrcl",
            "--fast-fit",
            "--short-steps",
            "350",
        ]
    )
    assert [schedule(a, 100, t) for t in pairs] == [50, 75, 75, 75, 75]
    pairs["FinMME"]["gradients"]["vision"] = None
    assert not choose_budget(pairs, 52200)["fast_fit"]
    assert choose_budget(pairs, 20000)["below_224"]
    with pytest.raises(SystemExit):
        arguments(["speed", "--fast-fit"])
    with pytest.raises(SystemExit):
        arguments(["speed", "--engine", "vllm", "--short-mrcl", "--short-steps", "333"])


@pytest.mark.parametrize("turbo", [False, True])
def test_audit_same_batch(monkeypatch, tmp_path, turbo):
    import json
    import time

    from run import schedule
    from scripts.v7 import speed

    p = tiny(True)
    p.a.speed_tasks = ["Puzzle", "MedBookVQA", "We-Math2", "Navigation", "FinMME"]
    p.a.short_mrcl = p.a.fast_fit = True
    p.a.batch_sampling = p.a.fast_rollout = turbo
    p.a.micro_tokens = 8192
    p.a.batch = 2
    p.a.timed_steps = 1
    p.a.budget_file = tmp_path / "budget.json"
    monkeypatch.setenv("MATC_SHORT_STOP_AT", str(int(time.time()) + 52200))
    # A 0.5% quota rounds to zero text channels in this tiny model.
    monkeypatch.setattr(
        speed,
        "representative",
        lambda branches: {g.group_id: [0, 1] for gs in branches for g in gs},
    )
    monkeypatch.setattr(speed, "check_decoder", lambda *args: None)
    for name in ["synchronize", "reset_peak_memory_stats", "max_memory_allocated"]:
        monkeypatch.setattr(torch.cuda, name, lambda: 0)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (1, 2))
    rows = [{"task": "Puzzle", "id": i, "a": "A"} for i in range(4)]
    speed.benchmark(p, {k: {"fit": rows} for k in p.a.speed_tasks}, schedule)
    report = json.loads(p.a.budget_file.read_text())
    assert report["grad_check"] and len(report["pairs"]) == 5
    assert p.completions == 40
    if turbo:
        assert all(
            r["seeded_tokens"] == r["batched_tokens"] == 10
            for r in report["pairs"].values()
        )
        assert not p.batch_rng

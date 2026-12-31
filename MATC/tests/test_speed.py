"""CPU tests for accelerator boundaries. They do not emulate a CUDA driver."""

import copy
from types import SimpleNamespace as NS

import pytest
import torch
from conftest import make_qwen_vl_batch, make_tiny_qwen3_vl

from run import arguments
from scripts.v7 import engine
from scripts.v7.policy import Policy, TokenLogP
from scripts.v7.speed import projected, representative
from scripts.v7.tickets import activate, groups, parameters


def test_settings():
    a = arguments(["speed", "--engine", "vllm"])
    assert a.gen_batch == 64 and a.micro_batch == 4 and a.kv_gib == 12 and a.bucket
    src = arguments(["train", "--benchmark", "mrcl", "--profile", "full"])
    for k in (
        "lr",
        "profile",
        "backbone",
        "group",
        "cal",
        "gate",
        "reward",
        "batch",
        "max_new_tokens",
        "draws",
        "h",
        "history",
        "steps",
    ):
        assert getattr(a, k) == getattr(src, k)
    assert projected({"a": [2, 4], "b": [6]}, {"a": 300, "b": 600}) == 1.25
    with pytest.raises(SystemExit):
        arguments(["train", "--engine", "vllm"])


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_logp_and_derivative(dtype):
    x = torch.randn(3, 518, 91, dtype=dtype, requires_grad=True)
    y = torch.randint(91, (3, 518))
    g = torch.randn_like(y, dtype=torch.float32)
    y1 = TokenLogP.apply(x[:, :-1], y[:, :-1])
    logits = x[:, :-1].float()
    y2 = logits.gather(-1, y[:, :-1, None]).squeeze(-1) - logits.logsumexp(-1)
    torch.testing.assert_close(y1, y2)
    torch.testing.assert_close(
        torch.autograd.grad(y1, x, g[:, :-1])[0],
        torch.autograd.grad(y2, x, g[:, :-1])[0],
    )


def test_worker_env(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,7")
    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("WORLD_SIZE", "2")
    env = engine.child_env(1)
    assert (
        env["CUDA_VISIBLE_DEVICES"] == "7"
        and "RANK" not in env
        and "WORLD_SIZE" not in env
    )
    assert env["VLLM_ENABLE_V1_MULTIPROCESSING"] == "0"


def test_decode_synchronizes_and_restores_order():
    calls = []
    names = {"language_model.model.mlp.weight"}
    model = NS(
        load_weights=lambda weights: calls.append(list(weights)) or names,
        named_parameters=lambda: [(k, None) for k in names],
    )
    ids = [12, 10, 10, 10, 10, 13]

    def generate(prompts, sampling_params, use_tqdm):
        assert all(prompt["prompt_token_ids"] == [12, 10, 13] for prompt in prompts)
        assert sampling_params[1].seed == 106 and sampling_params[0].n == 2
        assert all(
            x.stop_token_ids == [2] and x.max_tokens == 2048 and x.temperature == 0.8
            for x in sampling_params
        )
        assert torch.equal(
            prompts[1]["multi_modal_data"]["image"]["image_embeds"], features[4:]
        )
        calls.append("decode")
        return [
            NS(
                prompt_token_ids=ids,
                outputs=[NS(index=1, token_ids=[5, 2]), NS(index=0, token_ids=[3, 2])],
            )
            for i in range(2)
        ]

    llm = NS(
        apply_model=lambda f: f(model),
        reset_prefix_cache=lambda: calls.append("reset") or True,
        llm_engine=NS(reset_encoder_cache=lambda: calls.append("encoder")),
        generate=generate,
    )
    features = torch.randn(8, 64)
    req = (
        [(ids, [1, 4, 4], 2, seed) for seed in [104, 106]],
        8,
        10,
        [10, 11, 12],
        [2],
        0.8,
        2048,
        1.0,
        True,
    )
    for val in [1, 2]:
        assert (
            engine.decode(llm, {"updated": val}, features, req, NS)
            == [[3, 2], [5, 2]] * 2
        )
        assert calls[-4:] == [[("updated", val)], "reset", "encoder", "decode"]
    with pytest.raises(ValueError):
        engine.image_placeholder([10, 2, 10], 10, 2)
    with pytest.raises(RuntimeError):
        engine.sync(
            NS(load_weights=lambda w: set(), named_parameters=model.named_parameters),
            {},
        )


def tiny(bucket):
    a = arguments(
        ["speed", "--micro-batch", "2", "--group", "2"]
        + (["--bucket"] if bucket else [])
    )
    model = make_tiny_qwen3_vl()
    model.generation_config.eos_token_id = 2
    proc = NS(
        tokenizer=NS(pad_token_id=0),
        batch_decode=lambda ids, **kw: [r"\boxed{A}", r"\boxed{B}"] * (len(ids) // 2),
    )
    p = Policy(model, proc, a)
    p.ref = copy.deepcopy(model)

    def encoded(row):
        d = make_qwen_vl_batch(model, 1, seed=row["id"])
        return {
            "input_ids": d["prompt_ids"],
            "attention_mask": d["prompt_mask"],
            "image_grid_thw": d["image_grid_thw"],
            "pixel_values": d["pixel_values"],
        }

    p.encoded = encoded
    p.engine = NS(
        generate=lambda p, rows, temp: [[30, 32, 2], [40, 2], [2], [41, 42, 43, 2]]
    )
    return p


def test_sorted_backward_preserves_visual_groups_and_gradients():
    rows = [{"id": i, "task": "Puzzle", "a": "A"} for i in range(2)]
    grads = []
    for bucket in [False, True]:
        p = tiny(bucket)
        text, vision = groups(p.model)
        mask = representative((text, vision))
        assert mask and any(g.group_id in mask for g in vision)
        params = activate(p.model, parameters(vision))
        batch, stat = p.rollout(rows, True)
        assert (p.tokens, p.completions, p.truncated) == (10, 4, 0)
        assert stat["contrast"] == 2 and batch[3] == 10
        p.backward(batch, weighted=True)
        grads.append(
            (batch[-1], torch.cat([x.grad.flatten() for x in params.values()]))
        )
    assert grads[0][1].abs().sum() > 0
    for x, y in zip(*grads):
        torch.testing.assert_close(x, y, atol=2e-5, rtol=1e-4)


def test_bridge_sends_live_deepstack_and_checks_stop(monkeypatch):
    p = tiny(True)
    p.a.max_new_tokens = 8
    first = {"id": 1, "task": "Puzzle", "a": "A"}
    other = dict(first)
    rows = [first, first, other, other]
    assert list(engine.requests(rows, 0.8)) == [[[first, 2], [other, 2]]]
    assert len(list(engine.requests(rows, 0.0, limit=2))) == 2
    b = engine.Rollouts.__new__(engine.Rollouts)
    b.buffer = torch.empty((8, 144))
    b.pointers = {k: v.data_ptr() for k, v in p.model.named_parameters()}
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)

    def call(data):
        records, offset, *_ = data
        assert (
            offset == 8 and len(records) == 2 and records[1][-1] - records[0][-1] == 2
        )
        return [[2]] * 4

    b.call = call
    b.generate(p, rows, 0.8)
    initial = b.buffer.clone()
    assert initial[:, 48:].abs().sum() > 0
    with torch.no_grad():
        p.visual.merger.linear_fc2.bias.add_(1)
    b.generate(p, rows, 0.8)
    assert not torch.equal(initial, b.buffer)
    b.call = lambda data: [[10]] * 4
    with pytest.raises(RuntimeError, match="stop"):
        b.generate(p, rows, 0.8)


def test_fit_timer_on_tiny_qwen(monkeypatch, capsys):
    from run import schedule
    from scripts.v7 import speed

    p = tiny(True)
    p.engine = NS(generate=p.engine.generate)
    p.a.speed_tasks = ["Puzzle"]
    p.a.timed_steps = 1
    p.a.batch = 2
    src = {k: v.detach().clone() for k, v in p.model.named_parameters()}
    monkeypatch.setattr(speed, "check_decoder", lambda *a: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (1, 2))
    rows = [{"task": "Puzzle", "id": i, "a": "A"} for i in range(4)]
    speed.benchmark(p, {"Puzzle": {"fit": rows}}, schedule)
    logs = capsys.readouterr().out
    assert logs.count("fit_tok_s") == 2 and "Fit-only projection" in logs
    assert all(torch.equal(src[k], v) for k, v in p.model.named_parameters())


def test_engine_resume_isolation(tmp_path):
    from scripts.v7.train import configure

    a = arguments(
        [
            "train",
            "--benchmark",
            "mrcl",
            "--profile",
            "full",
            "--engine",
            "vllm",
            "--output-dir",
            str(tmp_path),
        ]
    )
    a.world_size = 1
    configure(a, "device", "revision")
    a.resume = True
    configure(a, "device", "revision")
    a.engine = "hf"
    with pytest.raises(SystemExit, match="engine"):
        configure(a, "device", "revision")


def test_rtx_schedule_and_sampling():
    from run import schedule
    from scripts.v7.data import SEQUENCES

    a = arguments(["speed", "--engine", "vllm", "--rtx96"])
    assert [schedule(a, 900, t) for t in SEQUENCES["mrcl"]] == [300, 400, 400, 400, 400]
    assert (a.batch, a.group, a.max_new_tokens, a.lr, a.eval_limit) == (
        32,
        8,
        2048,
        5e-6,
        0,
    )
    assert (a.micro_tokens, a.kv_gib, a.gen_batch, a.micro_batch) == (8192, 18, 96, 8)
    p = tiny(True)
    p.a = a
    assert p.penalty(0.8) == p.penalty(0.0) == 1.0
    p.mode = "eval"
    assert p.penalty(0.0) == 1.05 and p.penalty(0.5) == 1.0
    with pytest.raises(SystemExit):
        arguments(["speed", "--engine", "vllm", "--rtx96", "--steps", "42"])


def test_padded_token_budget_preserves_long_answers_and_order():
    p = tiny(True)
    p.a.micro_tokens = 26
    p.a.micro_batch = 8
    rows = [{"id": i} for i in range(5)]
    answers = [torch.ones(n, dtype=torch.long) for n in [4, 2, 30, 5, 1]]
    seen = []
    for idx, inp, y, mask in p.chunks(rows, answers):
        seen += idx
        assert len(idx) == 1 or len(idx) * (inp["input_ids"].size(1) + y.size(1)) <= 26
        assert mask.sum(1).tolist() == [len(answers[i]) for i in idx]
    assert seen == [4, 1, 0, 3, 2]


def test_usage_stats_and_paired_gate():
    from scripts.v7 import parallel
    from scripts.v7.utilization import Monitor

    m = Monitor.__new__(Monitor)
    m.samples = [("rollout", 94, 74, 54), ("update", 86, 81, 34)]
    stats = m.stats()
    assert stats["gpu_busy_pct"] == 90 and stats["device_peak_sampled_gib"] == 81
    assert not m.stats()
    p = NS(a=NS(rtx96=True), tokens=0, completions=0, truncated=0)
    p.sample = lambda rows, temp: (
        None,
        torch.tensor(rows, dtype=torch.float32)[:, None],
    )
    assert parallel.gate_scores(p, [2, 1, 3], 4, 42) == [2, 1, 3]

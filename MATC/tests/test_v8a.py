import json
from types import SimpleNamespace

import pytest
import torch
from test_speed import tiny

from run import arguments, schedule
from scripts.v7.tickets import groups, parameters
from scripts.v7.v8_optim import JointAdam, lr_at
from scripts.v7.v8a import V8Run, slices, stream


def policy(tmp_path):
    p = tiny(True)
    p.ref = None
    p.a.method = "v8a"
    p.a.output_dir = tmp_path
    p.a.batch = 2
    p.a.short_mrcl = p.a.rtx96 = True
    p.a.history = 2
    p.a.speed_tasks = ["Puzzle"]
    p.engine = SimpleNamespace(
        generate=lambda p, rows, temp: [[30, 32, 2], [40, 2]] * (len(rows) // 2)
    )
    return p


def test_settings():
    a = arguments(
        [
            "speed",
            "--method",
            "v8a",
            "--engine",
            "vllm",
            "--output-dir",
            "x",
            "--speed-tasks",
            "Navigation",
        ]
    )
    assert (a.group, a.batch, a.lr, a.micro_tokens, a.kv_gib) == (8, 32, 5e-6, 4096, 8)
    assert [schedule(a, 100, t) for t in ("MedBookVQA", "Navigation")] == [300, 600]
    assert lr_at(0, 300, 5e-6) == 0
    assert lr_at(30, 300, 5e-6) == pytest.approx(5e-6)
    with pytest.raises(SystemExit):
        arguments(["speed", "--method", "v8a", "--engine", "vllm", "--fast-fit"])


def test_slices_are_disjoint():
    rows = list(range(16))
    batch = (rows, [[i] for i in rows], torch.arange(16), 16, None)
    split = list(slices(batch, 4, 1))
    assert sorted(x for b in split for x in b[0]) == rows
    assert all(b[0] == b[2].tolist() == [y[0] for y in b[1]] for b in split)
    it = stream(rows, 1)
    assert sorted(next(it) for _ in rows) == rows


def test_full_text_sparse_vision_and_rollback(tmp_path):
    p = policy(tmp_path)
    vision = groups(p.model)[1]
    opt = JointAdam(p.model, vision)
    params = dict(p.model.named_parameters())
    names = [k for k, x in params.items() if x.requires_grad]
    assert "lm_head.weight" in names
    assert any("embed_tokens" in k for k in names)
    assert set(names) == {k for k in params if not k.startswith("model.visual.")}
    opt.select({vision[0].group_id: [0]})
    start = {k: x.detach().clone() for k, x in params.items()}

    def step():
        for x in params.values():
            if x.requires_grad:
                x.grad = torch.ones_like(x)
        opt.step(0.01)

    step()
    assert all(not torch.equal(start[k], params[k]) for k in names)
    for k, x in params.items():
        if k not in names and k not in parameters(vision[:1]):
            assert torch.equal(x, start[k])
    for spec in vision[0].tensors:
        delta = (params[spec.name] - start[spec.name]).movedim(spec.axis, 0)
        assert delta[0].abs().sum() > 0 and delta[1:].abs().sum() == 0
    for best in [False, True]:
        state = opt.snapshot(tmp_path / "sample.pt", best)
        step()
        expected = [x.detach().clone() for x in params.values()]
        step()
        opt.restore(state)
        step()
        for x, y in zip(params.values(), expected, strict=True):
            torch.testing.assert_close(x, y, atol=0, rtol=0)


def test_benchmark_smoke(tmp_path):
    p = policy(tmp_path)
    rows = [{"id": i, "task": "Puzzle", "a": "A"} for i in range(20)]
    parts = {
        "fit": rows[:10],
        "vision": rows[10:14],
        "gate": rows[14:],
        "all_fit": rows,
    }
    run = V8Run(p.a, p, schedule)
    run.execute({"Puzzle": parts}, {})
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["complete"] and report["sizes"]["post_gate"] == 20
    assert report["winner"] == "text" and len(report["gate"]) == 2
    assert "restore_best" in report["timings_s"]
    assert not list(tmp_path.rglob("*.pt"))
    assert run.history["pi"] and set(run.history["pi"]) == parameters(run.branches[1])


def test_group_holdout_then_release(tmp_path, monkeypatch):
    from scripts.v7 import data

    args = SimpleNamespace(
        data_dir=tmp_path,
        benchmark="mrcl",
        sample=False,
        profile="main",
        method="v8a",
        seed=42,
        cal=4,
        gate=8,
        eval_limit=0,
    )
    monkeypatch.setitem(data.SEQUENCES, "mrcl", ("Puzzle",))
    folder = data.location(args)[1] / "Puzzle"
    folder.mkdir(parents=True)
    train = [{"id": str(i), "q": f"{i}-{j}"} for i in range(300) for j in range(2)]
    parts = {"train": train, "test": [{"id": "0", "q": "test"}]}
    counts = {k: len(v) for k, v in parts.items()}
    monkeypatch.setattr(
        data, "catalog", lambda _: {"Puzzle": {"rev": "test", "counts": counts}}
    )
    for k, rows in parts.items():
        (folder / k).write_text("".join(json.dumps(r) + "\n" for r in rows))
    data.write_json(
        folder / "manifest.json",
        {
            "revision": "test",
            "sample": False,
            "counts": counts,
            "parts": {k: [{"name": k}] for k in parts},
        },
    )
    tr, _ = data.read_data(args)
    split = tr["Puzzle"]
    assert not split["text"]
    ids = [{r["id"] for r in split[k]} for k in ("vision", "gate", "fit")]
    assert list(map(len, ids)) == [4, 8, 287]
    assert len(set.union(*ids)) == 299
    assert {r["q"] for r in split["all_fit"]} == {
        r["q"] for r in train if r["id"] != "0"
    }
    assert len(split["all_fit"]) == 598


def test_main_vision_winner_and_task_resume(tmp_path, monkeypatch):
    from scripts.v7 import v8a

    p = policy(tmp_path)
    p.a.command = "train"
    rows = [{"id": i, "task": "Puzzle", "a": "A"} for i in range(20)]
    parts = {
        "fit": rows[:10],
        "vision": rows[10:14],
        "gate": rows[14:],
        "all_fit": rows,
    }
    run = V8Run(p.a, p, lambda *args: 12)
    first = run.branches[1][0]
    mask = first.group_id
    monkeypatch.setattr(
        v8a,
        "propose",
        lambda *args: ({"gain": ({mask: [0]}, 0.0), "vis": ({mask: [1]}, 1.0)}, {}),
    )
    scores = iter([0.0, 1.0, 0.0])
    monkeypatch.setattr(v8a.dp, "gate_scores", lambda *args: [next(scores)] * 64)
    before = dict(p.model.named_parameters())[first.tensors[0].name].detach().clone()
    tr, te = {"Puzzle": parts}, {"Puzzle": rows[-2:]}
    run.execute(tr, te)
    assert run.reports[0]["winner"] == "gain"
    expected = {k: v.clone() for k, v in p.model.state_dict().items()}
    diff = (expected[first.tensors[0].name] - before).movedim(first.tensors[0].axis, 0)
    assert diff[0].abs().sum() > 0 and diff[1:].abs().sum() == 0
    with torch.no_grad():
        for x in p.model.parameters():
            x.zero_()
    resumed = V8Run(p.a, p, schedule)
    resumed.execute(tr, te)
    assert resumed.matrix == run.matrix
    for k, v in p.model.state_dict().items():
        assert torch.equal(v, expected[k])


def test_gspo_matches_explicit_sequence_clip(tmp_path):
    from scripts.v7.v8a import freeze_logps

    p = policy(tmp_path)
    JointAdam(p.model, groups(p.model)[1])
    prompts = [{"id": i, "task": "Puzzle", "a": "A"} for i in range(2)]
    batch, _ = p.rollout(prompts)
    rows, answers, adv, _, _ = batch
    old = freeze_logps(p, batch)
    # Out-of-clip for positive and negative advantage, then two interior cases.
    old -= torch.tensor([0.02, -0.01, 0.0001, -0.0001])[:, None]
    p.gspo_backward(batch, old)
    grad = p.model.lm_head.weight.grad.clone()
    p.model.zero_grad(set_to_none=True)
    for idx, inp, y, mask in p.chunks(rows, answers):
        inp = {
            **inp,
            "input_ids": torch.cat((inp["input_ids"], y), 1),
            "attention_mask": torch.cat((inp["attention_mask"], mask), 1),
        }
        logits = p.model(**inp, use_cache=False).logits[:, -y.size(1) - 1 : -1]
        lp = (logits / 0.8).log_softmax(-1).gather(-1, y.unsqueeze(-1)).squeeze(-1)
        ratio = (((lp - old[idx, : y.size(1)]) * mask).sum(1) / mask.sum(1)).exp()
        loss = -torch.minimum(ratio * adv[idx], ratio.clamp(0.9997, 1.0004) * adv[idx])
        (loss.sum() / len(rows)).backward()
    assert grad.abs().sum() > 0
    torch.testing.assert_close(grad, p.model.lm_head.weight.grad, rtol=2e-5, atol=2e-6)

"""No dataset, checkpoint or GPU downloads required."""

import copy
import json
from types import SimpleNamespace

import pytest
import torch
from conftest import make_qwen_vl_batch, make_tiny_qwen3_vl

from run import arguments, schedule
from scripts.v7 import diagnostics, experiments, mrcl, parallel
from scripts.v7.dense import DenseAdam
from scripts.v7.policy import Policy
from scripts.v7.table import compare
from scripts.v7.tickets import (
    SparseAdam,
    activate,
    first_step,
    groups,
    parameters,
    restore_patch,
)
from scripts.v7.train import metrics


def full(*args):
    return arguments(["train", "--profile", "full", "--benchmark", "mrcl", *args])


def test_full():
    a = full()
    assert (a.backbone, a.max_new_tokens, a.lr, a.batch * a.group, a.eval_limit) == (
        "q3-4b",
        2048,
        5e-6,
        256,
        0,
    )
    assert [schedule(a, 91, t) for t in ("MedBookVQA", "Puzzle")] == [300, 600]
    assert schedule(full("--epochs", "2"), 129, "FinMME") == 9
    assert schedule(full("--steps", "400"), 129, "FinMME") == 400
    for args in [
        ["--eval-limit", "128"],
        ["--batch", "17"],
        ["--group", "1"],
        ["--epochs", "0"],
        ["--lr", "nan"],
    ]:
        with pytest.raises(SystemExit):
            full(*args)
    assert first_step(torch.ones(1), a.lr).item() == pytest.approx(-5e-6)
    assert arguments(["train"]).lr == 1e-6


def test_mrcl_scoring():
    def row(t, a, tol=None):
        return {"task": t, "a": a, "tol": tol}

    rows = [
        row("Navigation", "U,L"),
        row("FinMME", "B,C"),
        row("Puzzle", "A"),
        row("We-Math2", "3;2"),
        row("FinMME", "1.02", 0.1),
    ]
    outputs = [r"\boxed{U,L}", r"\boxed{C}", "A: foo", "3;9", "1"]
    assert mrcl.evaluate(outputs, rows) == [1.0, 0.5, 1.0, 0.5, 1.0]
    assert mrcl.train_rewards([r"\boxed{U,R}"], rows[:1]) == ([0.5], [-0.5])
    assert mrcl.train_rewards(["A"], [rows[2]])[0] == [0.0]
    assert mrcl.evaluate(["A"], [rows[2]]) == [1.0]
    for train in (True, False):
        items = mrcl.content("We-Math2", "<image>\nSolve", train)
        assert [i["type"] for i in items] == ["text", "image", "text"]
        assert ("{{}}" in items[0]["text"]) != train


def test_restore_and_dense_update():
    model = make_tiny_qwen3_vl()
    orig = copy.deepcopy(model)
    text, vision = groups(model)
    assert text and vision
    patches = []
    for branch in (text, vision):
        mask = {branch[0].group_id: [0, 1]}
        opt = SparseAdam(model, text + vision, mask, lr=0.1)
        for p in model.parameters():
            if p.requires_grad:
                p.grad = torch.ones_like(p)
        opt.step()
        patches.append({"mask": mask, "master": opt.master()})
    for patch in patches:
        restore_patch(orig, text + vision, patch)
    assert all(torch.equal(x, y) for x, y in zip(orig.parameters(), model.parameters()))
    dense = DenseAdam(model, 0.1)
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    dense.step()
    assert all(
        not torch.equal(x, y) for x, y in zip(orig.parameters(), model.parameters())
    )
    restore_patch(orig, [], {"dense": True, "master": dense.master()})
    assert all(torch.equal(x, y) for x, y in zip(orig.parameters(), model.parameters()))


def test_qwen3_deepstack_and_grpo():
    a = full("--max-new-tokens", "3", "--group", "2")
    model = make_tiny_qwen3_vl()
    model.generation_config.eos_token_id = 2
    model.generation_config.pad_token_id = 0
    proc = SimpleNamespace(
        tokenizer=SimpleNamespace(pad_token_id=0),
        batch_decode=lambda ids, **kw: [r"\boxed{A}", r"\boxed{B}"][: len(ids)],
    )
    p = Policy(model, proc, a)
    p.ref = copy.deepcopy(model)

    def encode(rows):
        d = make_qwen_vl_batch(model, len(rows))
        return {
            "input_ids": d["prompt_ids"],
            "attention_mask": d["prompt_mask"],
            "pixel_values": d["pixel_values"],
            "image_grid_thw": d["image_grid_thw"],
        }

    p.encode = encode
    rows = [{"task": "Puzzle", "a": "A"}]
    _, vis = groups(model)
    activate(model, parameters(vis))
    p.visual_probe(rows[0])
    assert any(
        x.grad is not None and x.grad.abs().sum() > 0 for x in model.parameters()
    )
    with diagnostics.observe(p, {}):
        assert diagnostics.drift(p, rows)["d_z"] == pytest.approx(0)
    batch, stats = p.rollout(rows, True)
    assert stats["contrast"] == 1
    for weighted in (False, True):
        p.backward(batch, weighted)
        assert any(
            x.grad is not None and torch.isfinite(x.grad).all()
            for x in model.parameters()
        )
    assert p.sample(rows, 0.0)[1][0, 0].item() == 1


def test_audit(tmp_path):
    rows = [
        {"id": str(i), "image": str(i), "task": "Puzzle", "q": "Q", "a": "A"}
        for i in [1, 2, 2, 3]
    ]
    p = SimpleNamespace(
        mode="v7",
        a=SimpleNamespace(max_new_tokens=256, profile="fast", benchmark="mrcl"),
    )
    p.encoded = lambda r: {
        "image_grid_thw": torch.tensor([1, 1, 2 if r["id"] == "3" else 1])
    }

    def sample(panel, temp):
        p.capture.extend({"text": "A", "tokens": 1, "truncated": False} for _ in panel)
        return None, torch.tensor(
            [[float(x["id"] == y["id"]), 0.0, 0.0] for x, y in zip(panel, rows)]
        )

    p.sample = sample
    summary = experiments.audit(
        p, rows, "shuffle", 1024, 5, tmp_path / "T1-Puzzle-1024-shuffle"
    )
    assert summary["n"] == 3 and summary["image_gap"] == 1 and summary["mrcl"] == 1
    assert p.a.max_new_tokens == 256 and p.capture is None and p.mode == "v7"


def test_comparison(tmp_path):
    dirs = []
    for name in ("matc", "text"):
        d = tmp_path / name
        d.mkdir()
        dirs.append(d)
        a = full("--method", name)
        config = vars(a)
        (d / "config.json").write_text(json.dumps(config, default=str))
        acc = [[0.1] * 5] + [[0.4 if name == "matc" else 0.3] * 5 for i in range(5)]
        data = {
            "tasks": ["MedBookVQA", "Navigation", "We-Math2", "Puzzle", "FinMME"],
            "reports": [{"steps": 600, "winner": "text"}] * 5,
            "accuracy": acc,
            "stats": {"seconds": 5},
            "percent": metrics(acc),
        }
        (d / "results.json").write_text(json.dumps(data))
    assert "WIN" in compare(dirs)
    config["group"] = 3
    (d / "config.json").write_text(json.dumps(config, default=str))
    with pytest.raises(ValueError, match="Protocols"):
        compare(dirs)


def test_distributed_batch(monkeypatch):
    # Simulate the other half with matching lengths but different prompts.
    monkeypatch.setattr(parallel, "world", lambda: 2)
    monkeypatch.setattr(parallel, "rank", lambda: 1)
    monkeypatch.setattr(parallel, "sum_tensor", lambda t: t * 2)
    p = SimpleNamespace(device="cpu", tokens=0, completions=0, truncated=0)

    def rollout(rows):
        p.tokens += 6
        return (rows, [], None, 6, None), {
            "reward": 0.2,
            "contrast": 1,
            "format_only": 0,
        }

    p.rollout = rollout
    batch, stats = parallel.fit_batch(p, list(range(4)))
    assert (
        batch[0] == [1, 3]
        and batch[3] == 12
        and stats["contrast"] == 2
        and p.tokens == 12
    )


def test_branches_on_saved_task(tmp_path, monkeypatch):
    """Training one selected suffix never loads that task's final parameters as its start."""
    from scripts.v7 import tickets
    from scripts.v7.train import Run

    a = arguments(
        ["train", "--profile", "smoke", "--benchmark", "mrcl", "--steps", "5"]
    )
    a.output_dir = tmp_path
    model = make_tiny_qwen3_vl()
    p = SimpleNamespace(
        a=a,
        model=model,
        ref=None,
        tokens=0,
        truncated=0,
        completions=0,
        device=torch.device("cpu"),
    )
    runner = Run(a, p, schedule)
    runner.budget = 200
    mask = {runner.branches[0][0].group_id: [0]}
    original = copy.deepcopy(model)

    def sample(rows, temp):
        return [], torch.zeros(len(rows), 3)

    p.sample = sample
    p.rollout = lambda rows, vis=False: (None, {"contrast": 1})

    def backward(batch, weighted=False):
        for x in model.parameters():
            if x.requires_grad:
                x.grad = torch.ones_like(x)

    p.backward = backward
    monkeypatch.setattr(tickets, "update_history", lambda *args, **kwargs: 0)
    monkeypatch.setattr(diagnostics, "drift", lambda *a: {"d_z": 0})
    rows = [{"id": str(i), "task": "Puzzle", "image": str(i)} for i in range(a.cal)]
    tr = {"Puzzle": {"fit": rows, "vision": rows}}
    ticket = tmp_path / "ticket-01.pt"
    torch.save({"mask": mask, "master": {"intentionally_invalid": None}}, ticket)
    opts = SimpleNamespace(
        index=0, horizons=[1, 2], arms=["text", "gain", "gain2", "vis", "answer"]
    )
    result = {"reports": [{"warm": 1, "steps": 5}]}
    experiments.branch(runner, tr, {"Puzzle": rows}, opts, result, [ticket])
    measured = json.loads((tmp_path / "branches.json").read_text())["observations"]
    assert {(row["arm"], row["h"]) for row in measured} == {
        (arm, h) for arm in ("text", "gain") for h in (1, 2, 4)
    }
    assert all(
        torch.equal(x, y) for x, y in zip(original.parameters(), p.ref.parameters())
    )


@pytest.mark.parametrize(
    "method", ["text", "recal", "raw2", "answer", "matc", "dense", "matc_short"]
)
def test_full_run_resume_two_tasks(tmp_path, method):
    """Exercise generation, gradients, history and replay without the external weights."""
    from scripts.v7.train import Run

    def make_run():
        a = full(
            "--method",
            "matc" if method == "matc_short" else method,
            "--steps",
            "3",
            "--batch",
            "1",
            "--group",
            "2",
            "--cal",
            "2",
            "--history",
            "1",
            "--h",
            "1",
            "--max-new-tokens",
            "3",
            "--output-dir",
            str(tmp_path),
        )
        a.short_mrcl = method == "matc_short"
        model = make_tiny_qwen3_vl()
        model.generation_config.eos_token_id = 2
        model.generation_config.pad_token_id = 0
        proc = SimpleNamespace(
            tokenizer=SimpleNamespace(pad_token_id=0),
            batch_decode=lambda ids, **kw: [
                r"\boxed{A}" if i % 2 == 0 else r"\boxed{B}" for i in range(len(ids))
            ],
        )
        p = Policy(model, proc, a)

        def encode(rows):
            d = make_qwen_vl_batch(model, len(rows))
            return {
                "input_ids": d["prompt_ids"],
                "attention_mask": d["prompt_mask"],
                "pixel_values": d["pixel_values"],
                "image_grid_thw": d["image_grid_thw"],
            }

        p.encode = encode
        r = Run(a, p, schedule)
        r.budget = 2000
        return r

    tr, te = {}, {}
    for t in ["MedBookVQA", "Puzzle"]:
        rows = [{"task": t, "id": str(i), "a": "A", "image": str(i)} for i in range(11)]
        tr[t] = {
            "text": rows[:2],
            "vision": rows[2:4],
            "gate": rows[4:6],
            "fit": rows[6:9],
            "dropped": 0,
            "unique": 9,
        }
        te[t] = rows[9:]
    r = make_run()
    r.execute(tr, te)
    resume = make_run()
    resume.execute(tr, te)
    assert len(resume.matrix) == 3
    if method == "matc_short":
        assert resume.matrix[0] == [None, None] and resume.matrix[1][1] is None
        assert resume.reports[-1]["history_images"] == 0
        assert metrics(resume.matrix)["Learn"] is None
    assert all(
        torch.equal(a, b)
        for a, b in zip(r.policy.model.parameters(), resume.policy.model.parameters())
    )
    assert (tmp_path / "live.md").exists()

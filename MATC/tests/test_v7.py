"""Offline checks for the single-GPU V7 runner."""

import io
import json

import pytest
import torch
from conftest import make_tiny_qwen2_5_vl
from PIL import Image

from run import arguments, schedule
from scripts.v7 import data
from scripts.v7.policy import advantage, objective, score
from scripts.v7.tickets import SparseAdam, decide, first_step, groups
from scripts.v7.train import metrics


def test_pinned_plan():
    a = arguments(["train", "--profile", "main", "--download"])
    assert a.backbone == "7b" and a.group == 8 and a.batch == 16
    assert schedule(a, 897) == 64
    assert data.SEQUENCES["p1"] == ("GQA", "Geometry3K")
    assert sum(v["counts"]["train"] for v in data.ICML.values()) == 171098
    assert sum(v["counts"]["test"] for v in data.ICML.values()) == 31876
    with pytest.raises(SystemExit):
        arguments(["train", "--profile", "main", "--sample"])


def test_download_index_leakage_and_restart(tmp_path, monkeypatch):
    a = arguments(
        ["data", "--benchmark", "geometry3k", "--sample", "--data-dir", str(tmp_path)]
    )
    calls = []

    def fetch(meta, entry, target):
        calls.append(entry["path"])

    def rows(path):
        # First two images overlap test. Each train image has two prompts.
        for i in range(20 if "train" in path.name else 2):
            buf = io.BytesIO()
            Image.new("RGB", (4, 4), (i, 10, 0)).save(buf, format="PNG")
            for j in range(2):
                yield buf.getvalue(), str(j), "yes", None

    monkeypatch.setattr(data, "download", fetch)
    monkeypatch.setattr(data, "parquet_rows", rows)
    data.prepare(a)
    data.prepare(a)
    assert len(calls) == 2
    b = arguments(
        [
            "check",
            "--benchmark",
            "geometry3k",
            "--profile",
            "smoke",
            "--sample",
            "--data-dir",
            str(tmp_path),
        ]
    )
    tr, te = data.read_data(b)
    parts = tr["Geometry3K"]
    assert parts["dropped"] == 4
    seen = {r["id"] for r in te["Geometry3K"]}
    for k in ("text", "vision", "gate", "fit"):
        curr = {r["id"] for r in parts[k]}
        assert curr and not curr & seen
        seen.update(curr)


def test_verifier():
    r = {"task": "Geometry3K", "a": "0.5"}
    assert score(r"<think>x</think>\boxed{\frac{1}{2}}", r) == (1, 1, 1)
    assert score(r"\boxed{0.5}", r) == (1, 0, 1)
    assert score("0.5", r) == (0, 0, 0)
    assert score(r"\boxed{A}", {"task": "FinMME", "a": "A,C"})[0] == 0.5
    assert score(r"\boxed{U,R}", {"task": "Navigation", "a": "U,R,D"})[0] == 0


def test_weighted_loss_and_padding():
    x = torch.tensor([[-1.0, -2.0], [-3.0, -4.0]], requires_grad=True)
    ref = x.detach() + 0.1
    rewards = torch.tensor([[1.0, 0.0]])
    adv = advantage(rewards).flatten()
    w = torch.tensor([[1.0, 1.0], [1.0, 0.0]])
    objective(x, ref, adv, w, 3).backward()
    assert torch.allclose(
        x.grad, (-adv[:, None] + 0.01 * (1 - torch.exp(ref - x.detach()))) * w / 3
    )
    assert not advantage(torch.ones((1, 2))).any()


def test_sparse_optimizer_bitwise():
    m = make_tiny_qwen2_5_vl()
    t, v = groups(m)
    active = [t[0], v[0]]
    before = {k: p.detach().clone() for k, p in m.named_parameters()}
    opt = SparseAdam(m, t + v, {g.group_id: [0, 2] for g in active})
    for p in m.parameters():
        if p.requires_grad:
            p.grad = torch.randn_like(p)
    expected = {
        s.name: before[s.name].index_select(s.axis, idx)
        + first_step(p.grad.index_select(s.axis, idx))
        for s, p, idx, _ in opt.entries
    }
    opt.step()
    for s, p, idx, _ in opt.entries:
        assert torch.allclose(p.index_select(s.axis, idx), expected[s.name], atol=1e-9)
        before[s.name].index_copy_(s.axis, idx, p.detach().index_select(s.axis, idx))
    assert all(torch.equal(p, before[k]) for k, p in m.named_parameters())


def test_gate_and_metrics():
    base = [0.0] * 128
    win, rep = decide(
        base, {"gain": [1.0] * 128, "vis": [1.0] * 128}, {"gain": 1.0, "vis": 0.5}
    )
    assert win == "vis" and all(item["passed"] for item in rep.values())
    assert decide(base, {"gain": base}, {"gain": 0})[0] == "text"
    json.dumps(rep, allow_nan=False)
    stats = metrics([[0.3, 0.1], [0.7, 0.2], [0.6, 0.4]])
    assert [stats[k] for k in ("AvgAcc", "FM", "Learn", "Forget")] == pytest.approx(
        [50, -5, 30, 10]
    )

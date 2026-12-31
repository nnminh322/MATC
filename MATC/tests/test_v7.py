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


def test_diagnostic_counts_and_padded_concentration():
    from scripts.v7.diagnostics import concentration, contrast

    acc = torch.tensor([[0.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.5, 0.5]])
    assert contrast(acc, torch.tensor([[1, 0], [1, 1], [1, 0], [0, 0]])) == {
        "zero": 1,
        "full": 1,
        "mixed": 1,
        "zero_rate": 0.25,
        "full_rate": 0.25,
        "mixed_rate": 0.25,
        "constant_partial": 1,
        "format_only": 1,
    }
    delta = torch.tensor([[1.0, 3.0, 100.0], [0.0, 0.0, 9.0]])
    assert concentration(delta, torch.tensor([[1, 1, 0], [1, 1, 0]])) == {
        "sequences": 2,
        "zero_delta": 1,
        "top10_share": 0.75,
    }
    assert concentration(delta, torch.zeros_like(delta))["top10_share"] is None


def test_independent_audit_and_rejections():
    from scripts.v7.diagnostics import audit_gate, audit_panel, summarize

    a = arguments(["train", "--profile", "smoke", "--diag-images", "3"])

    def rows(chars):
        return [{"id": c} for c in chars]

    parts = {
        "fit": rows("abcdbaefghhi"),
        "text": rows("e"),
        "vision": rows("f"),
        "gate": rows("g"),
    }
    assert audit_panel(parts, a, 1, 1) == rows("hi")
    assert not audit_panel(parts, a, 5, 1)
    scores = {"text": [0.5, 0.5], "vis": [0.5, 1.0], "gain": [0.0, 0.5]}
    decision = {"vis": {"passed": False}, "gain": {"passed": False}}
    audit = {"text": [0.5, 0.5], "vis": [0.0, 0.5], "gain": [0.5, 1.0]}
    results = audit_gate(scores, decision, audit)
    assert results["vis"]["gate"]["delta"] == 0.25
    assert results["vis"]["audit"]["delta"] == -0.25
    decisions = summarize([{"diagnostics": {"trials": results}}])
    assert decisions["audit"]["positive_rejected"] == 1
    assert decisions["audit"]["rejected_among_positive"] == 1
    assert summarize([])["audit"]["rejected_among_positive"] is None


def test_diagnostic_selection_preserves_policy(tmp_path):
    """Real MLP groups and optimizer, scripted scores and gradients. Exercise an accepted trial."""
    from copy import deepcopy
    from types import SimpleNamespace

    from scripts.v7.report import show
    from scripts.v7.train import Run

    def launch(enabled):
        a = arguments(["train", "--profile", "smoke", "--benchmark", "geometry3k"])
        a.diagnostics = enabled
        a.output_dir = tmp_path / str(enabled)
        a.output_dir.mkdir()
        model = make_tiny_qwen2_5_vl().bfloat16()
        policy = SimpleNamespace(
            model=model,
            ref=deepcopy(model),
            a=a,
            device=torch.device("cpu"),
            tokens=0,
            completions=0,
            truncated=0,
        )
        trial = Run(a, policy, schedule)
        trial.budget = 1500
        # Anchor only. No behavioral history on task 1.
        trial.history["z"] = {
            g.group_id: torch.ones(g.num_channels) for g in trial.branches[1]
        }

        def sample(rows, temp):
            policy.model.eval()
            policy.completions += len(rows)
            policy.tokens += len(rows)
            values = torch.rand(len(rows), 3)
            if temp == 0.5:
                vision_changed = any(
                    not torch.equal(p, q)
                    for (k, p), q in zip(
                        model.named_parameters(), policy.ref.parameters()
                    )
                    if "visual" in k
                )
                values[:, 0] = float(vision_changed)
            return None, values

        policy.sample = sample
        policy.rollout = lambda inputs, vis=False: (None, {"contrast": 1})

        def backward(batch, weighted=False):
            for p in model.parameters():
                if p.requires_grad:
                    p.grad = torch.ones_like(p)

        policy.backward = backward

        def rows(prefix, n):
            return [
                {"id": f"{prefix}{i}", "task": "Geometry3K", "image": f"{prefix}{i}"}
                for i in range(n)
            ]

        parts = {
            k: rows(k, n)
            for k, n in (("text", 4), ("vision", 4), ("gate", 64), ("fit", 32))
        }
        parts.update(dropped=0, unique=104)
        opt, info, step = trial.select(parts, 3, 700)
        trial.learn(opt, parts["fit"], step, 3, 700)
        return info, model, trial

    off, m0, _ = launch(False)
    on, m1, run = launch(True)
    assert off["winner"] == on["winner"] == "gain"
    assert off["gate"] == on["gate"] and off["mask"] == on["mask"]
    assert all(torch.equal(p, q) for p, q in zip(m0.parameters(), m1.parameters()))
    d = on["diagnostics"]
    assert d["before_text"] == d["after_text"]
    t = d["trials"]["gain"]
    assert t["cost"]["pi"]["risk"] == 0 and t["cost"]["z"]["risk"] > 0
    assert t["vision_update"]["master_fraction"] == 1.0
    assert 0 < t["vision_update"]["model_fraction"] < 1
    assert t["audit"]["delta"] == 1
    d["drift"] = {}
    run.reports = [on]
    run.matrix = [[0.0], [1.0]]
    run.persist(["Geometry3K"])
    show(run.out)

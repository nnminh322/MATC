"""MRCL short schedule, matched metric cells and interruption recovery."""

import json
from types import SimpleNamespace

import pytest
import torch
from conftest import make_tiny_qwen3_vl

from run import arguments, plan, schedule
from scripts.v7.data import SEQUENCES
from scripts.v7.table import compare
from scripts.v7.train import Run, metrics


def args(command="train"):
    return arguments(
        [
            command,
            "--benchmark",
            "mrcl",
            "--profile",
            "full",
            "--short-mrcl",
            "--engine",
            "vllm",
        ]
    )


def test_budget_and_metrics(capsys):
    a = args("plan")
    assert [schedule(a, 900, t) for t in SEQUENCES["mrcl"]] == [32, 48, 48, 48, 48]
    assert a.rtx96 and (
        a.group,
        a.batch,
        a.max_new_tokens,
        a.h,
        a.cal,
        a.gate,
        a.draws,
    ) == (8, 32, 2048, 4, 128, 512, 4)
    plan(a)
    report = capsys.readouterr().out
    assert "'evaluation': 18096" in report and "127,664 completions" in report
    full = [[0.01 * (i + 1) * (j + 2) for j in range(5)] for i in range(6)]
    seen = [
        [x if j < i else None for j, x in enumerate(row)] for i, row in enumerate(full)
    ]
    one, two = metrics(full), metrics(seen)
    assert two["Learn"] is None
    for key in ("MFN", "MFT", "MTA", "FM", "Forget"):
        assert one[key] == two[key]


def test_resume_evaluation_and_wall_stop(tmp_path):
    a = args()
    a.output_dir = tmp_path
    p = SimpleNamespace(
        tokens=0,
        completions=0,
        truncated=0,
        device=torch.device("cpu"),
        model=make_tiny_qwen3_vl(),
    )
    run = Run(a, p, schedule)
    data = {"A": list(range(301)), "B": [1]}
    run.evaluate(data)
    seen = []

    def sample(rows, temp):
        assert temp == 0
        seen.extend(rows)
        run.stop_at = 1
        return None, torch.tensor([[float(x % 2), 0.0, 0.0] for x in rows])

    p.sample = sample
    with pytest.raises(SystemExit, match="Time budget reached"):
        run.evaluate(data)
    assert len(seen) == 256 and run.matrix == [[None, None]]
    resume = Run(a, p, schedule)
    resume.matrix = run.matrix
    resume.evaluate(data)
    assert seen == list(range(301))
    assert resume.matrix[-1] == [150 / 301, None]


def test_short_table(tmp_path):
    paths = []
    for method in ("text", "matc"):
        out = tmp_path / method
        out.mkdir()
        paths.append(out)
        a = args()
        a.method = method
        tasks = list(SEQUENCES["mrcl"])
        matrix = [[0.45 if j < i else None for j in range(5)] for i in range(6)]
        (out / "config.json").write_text(json.dumps(vars(a), default=str))
        result = {
            "tasks": tasks,
            "accuracy": matrix,
            "reports": [
                {"winner": "text", "steps": schedule(a, 500, t)} for t in tasks
            ],
            "stats": {"seconds": 4000},
            "percent": metrics(matrix),
        }
        (out / "results.json").write_text(json.dumps(result))
    text = compare(paths)
    assert text.splitlines()[-1].startswith("| MATC (ours, 224 steps)")
    assert text.splitlines()[-1].count("45.00") == 8

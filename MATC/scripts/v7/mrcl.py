"""Adapter to the MRCL prompts, training rewards and evaluator already in this repo."""

import json
import re
from functools import lru_cache

import yaml

from .data import ROOT, download


@lru_cache
def prompts():
    return yaml.safe_load((ROOT / "src/dataset/prompts_2.yaml").read_text())


def originals(base, meta, task, split, rows):
    # Older indexes deliberately stripped <image> and surrounding whitespace.
    name = f"{task}/jsons/{split}/data.json"
    path = base / ".raw" / name
    download(meta, next(f for f in meta["files"] if f["path"] == name), path)
    entries = json.loads(path.read_bytes())
    if len(entries) != len(rows):
        raise ValueError(f"Wrong MRCL index size: {name}")
    for row, source in zip(rows, entries, strict=True):
        q, ans = source["conversations"][:2]
        raw = q["value"]
        if (
            raw.replace("<image>", "").strip() != row["q"]
            or str(ans["value"]).strip() != row["a"]
        ):
            raise ValueError(f"Rebuild the MRCL index: {name}")
        row.update(raw=raw, question_id=source["id"])


def content(task, question, training):
    template = prompts()["Math" if task == "We-Math2" else task]
    text = (
        template.replace("\n", " ").format(question=question)
        if training
        else template.replace("{question}", question).replace("\n", " ")
    )
    if "<image>" not in text:
        text = "<image>" + text
    if text.count("<image>") != 1:
        raise ValueError("Expected one MRCL image")
    items = []
    for part in re.split("(<image>)", text):
        if part == "<image>":
            items.append({"type": "image"})
        elif part.strip() or (part and not training):
            items.append({"type": "text", "text": part.strip() if training else part})
    return items


def final_answer(text):
    # src/eval/inference.py, including the missing-box fallback and "A: ..." handling.
    from src.train.reward_funcs import extract_last_boxed

    pred = extract_last_boxed(text)
    pred = pred.strip() if pred else text
    opt = re.match(r"^([^:]+):.*", pred, re.DOTALL)
    if opt and len(opt[1].strip()) == 1 and opt[1].strip().isalpha():
        return opt[1].strip()
    return pred


def evaluate(texts, rows):
    from src.eval.eval import ExactMatchEvaluator

    # The upstream functions set result["correct"] in place, including partial credit.
    by_task = {}
    records = []
    for text, row in zip(texts, rows, strict=True):
        record = {
            "ground_truth": row["a"],
            "model_answer": final_answer(text),
            "tolerance": row.get("tol"),
        }
        records.append(record)
        by_task.setdefault(row["task"], []).append(record)
    for task, batch in by_task.items():
        evaluator = ExactMatchEvaluator(task, None, None)
        evaluator.load_results = lambda batch=batch: batch
        evaluator.save_results = lambda *args: None
        if task == "FinMME":
            evaluator.evaluate_FinMME()
        else:
            evaluator.evaluate()
    return [float(r["correct"]) for r in records]


def train_rewards(texts, rows):
    from src.train import reward_funcs, reward_funcs_FinMME, reward_funcs_navigation

    fn = {"Navigation": reward_funcs_navigation, "FinMME": reward_funcs_FinMME}.get(
        rows[0]["task"], reward_funcs
    )
    comps = [[{"content": t}] for t in texts]
    acc = fn.accuracy_reward(
        comps, [r["a"] for r in rows], tolerance=[r.get("tol") for r in rows]
    )
    return acc, fn.length_reward(comps)

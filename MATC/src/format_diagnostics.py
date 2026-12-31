"""Spurious vs. real forgetting: how much of an accuracy drop on an old task is a *format* failure?

Reads <results_dir>/<after_task>/<eval_task>/merge.jsonl (eval.sh layout; works for IAT-CL and for the
GSPO/CPO baselines) and reports per (after i, on j):
  acc        accuracy from evaluation_stats.txt
  boxed      % responses containing \\boxed{...}
  trunc      % responses cut at max length (finish_reason == "length")
  type_ok    % answers whose type matches the ground truth (letter list / number / text)
  alpha_ok   for letter answers: % whose letters are within the task's answer alphabet (e.g. U/D/L/R vs A-E)
  fmt_fail   % with no boxed answer, truncated, wrong type or wrong alphabet
For each old task j it also estimates which share of the accuracy drop a[j][j] -> a[T][j] coincides with
the rise in format failures (an upper bound on "spurious forgetting" in the sense of Zheng et al., ICLR 2025).

  python src/format_diagnostics.py --results_dir results/Qwen3-VL-2B/IAT-CL --datasets MedBookVQA Navigation We-Math2 Puzzle FinMME
"""
import argparse
import json
import os
import re

BOXED = re.compile(r"\\boxed\s*\{")
LETTERS = re.compile(r"[A-Za-z](\s*,\s*[A-Za-z])*")
NUMBER = re.compile(r"[-+]?\$?\d[\d,]*(\.\d+)?%?")


def ans_type(x):
    s = str(x).strip()
    if LETTERS.fullmatch(s):
        return "letters"
    if NUMBER.fullmatch(s.replace(" ", "")):
        return "number"
    return "text" if len(s) <= 64 else "free_text"


def letters_of(x):
    return set(re.findall(r"[A-Za-z]", str(x).upper()))


def read_acc(path):
    if not os.path.exists(path):
        return None
    m = re.search(r"Accuracy:\s*([0-9.]+)\s*%", open(path).read())
    return float(m.group(1)) if m else None


def file_stats(res_dir):
    path = os.path.join(res_dir, "merge.jsonl")
    if not os.path.exists(path):
        return None
    rows = [json.loads(l) for l in open(path) if l.strip()]
    if not rows:
        return None
    gts = [r.get("ground_truth", "") for r in rows]
    gts = [g[0] if isinstance(g, list) and g else g for g in gts]
    alphabet = set()
    for g in gts:
        if ans_type(g) == "letters":
            alphabet |= letters_of(g)
    if alphabet and "A" in alphabet and max(alphabet) <= "J":   # option letters: A..max seen
        alphabet |= {chr(c) for c in range(ord("A"), ord(max(alphabet)) + 1)}
    n = len(rows)
    c = {"boxed": 0, "trunc": 0, "type_ok": 0, "alpha_ok": 0, "alpha_n": 0, "fmt_fail": 0, "empty": 0}
    for r, g in zip(rows, gts):
        pred = str(r.get("model_pred", ""))
        ans = r.get("model_answer", "")
        boxed = bool(BOXED.search(pred))
        trunc = r.get("finish_reason") == "length"
        t_ok = ans_type(ans) == ans_type(g)
        a_ok = True
        if ans_type(g) == "letters":
            c["alpha_n"] += 1
            a_ok = ans_type(ans) == "letters" and letters_of(ans) <= alphabet
            c["alpha_ok"] += a_ok
        c["boxed"] += boxed
        c["trunc"] += trunc
        c["type_ok"] += t_ok
        c["empty"] += (str(ans).strip() == "")
        c["fmt_fail"] += (not boxed) or trunc or (not t_ok) or (not a_ok)
    out = {k: 100.0 * v / n for k, v in c.items() if k not in ("alpha_ok", "alpha_n")}
    out["alpha_ok"] = 100.0 * c["alpha_ok"] / c["alpha_n"] if c["alpha_n"] else None
    out["n"] = n
    out["acc"] = read_acc(os.path.join(res_dir, "evaluation_stats.txt"))
    return out


def matrix(results_dir, datasets):
    T = len(datasets)
    return [[file_stats(os.path.join(results_dir, datasets[i], datasets[j])) if j <= i else None
             for j in range(T)] for i in range(T)]


def fmt(x, nd=1):
    return "-" if x is None else f"{x:.{nd}f}"


def print_row(results_dir, datasets, t):
    """compact table used by iat_report after the evaluation of task t (1-based)"""
    print(f"{'eval on':<14}{'acc':>7}{'fmt_fail':>10}{'boxed':>8}{'trunc':>8}{'type_ok':>9}{'alpha_ok':>10}")
    for j in range(t):
        s = file_stats(os.path.join(results_dir, datasets[t - 1], datasets[j]))
        if s is None:
            continue
        print(f"{datasets[j]:<14}{fmt(s['acc'], 2):>7}{fmt(s['fmt_fail']):>10}{fmt(s['boxed']):>8}{fmt(s['trunc']):>8}"
              f"{fmt(s['type_ok']):>9}{fmt(s['alpha_ok']):>10}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", required=True)
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    D = args.datasets
    M = matrix(args.results_dir, D)
    T = len(D)
    last = max([i for i in range(T) if any(M[i][j] for j in range(i + 1))] or [-1])
    if last < 0:
        raise SystemExit(f"no merge.jsonl found under {args.results_dir}")
    for j in range(last + 1):
        print(f"\n=== evaluated on {D[j]} ===")
        print(f"{'after':<14}{'acc':>7}{'fmt_fail':>10}{'boxed':>8}{'trunc':>8}{'type_ok':>9}{'alpha_ok':>10}")
        for i in range(j, last + 1):
            s = M[i][j]
            if s:
                print(f"{D[i]:<14}{fmt(s['acc'], 2):>7}{fmt(s['fmt_fail']):>10}{fmt(s['boxed']):>8}{fmt(s['trunc']):>8}"
                      f"{fmt(s['type_ok']):>9}{fmt(s['alpha_ok']):>10}")
    summary = []
    print(f"\n{'old task':<14}{'acc drop':>10}{'fmt_fail rise':>15}{'share (upper bd)':>18}")
    for j in range(last):
        a, b = M[j][j], M[last][j]
        if not a or not b or a["acc"] is None or b["acc"] is None:
            continue
        drop = a["acc"] - b["acc"]
        rise = b["fmt_fail"] - a["fmt_fail"]
        share = max(0.0, min(rise, drop)) / drop if drop > 0 else None
        summary.append({"task": D[j], "acc_drop": drop, "fmt_fail_rise": rise, "format_share_upper_bound": share})
        print(f"{D[j]:<14}{drop:>10.2f}{rise:>15.2f}{fmt(share if share is None else 100 * share):>18}")
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"matrix": M, "summary": summary}, f, indent=2)


if __name__ == "__main__":
    main()

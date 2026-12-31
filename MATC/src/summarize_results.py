"""Accuracy matrix + MFT / MFN / MTA (Eq. 17 of the CPO paper) from eval.sh outputs.

  python src/summarize_results.py --results_dir ./results/Qwen3-VL-2B/IAT-CL \
      --datasets MedBookVQA Navigation We-Math2 Puzzle FinMME
a[i][j] = accuracy on task j after training task i  (results_dir/<task_i>/<task_j>/evaluation_stats.txt)
"""
import argparse
import os
import re

PAPER_2B = {  # Table 2, CPO paper v2 (Qwen3-VL-2B)
    "GSPO": (68.23, 48.64, 57.96),
    "CPO": (68.28, 57.82, 62.28),
}


def read_acc(path):
    if not os.path.exists(path):
        return None
    txt = open(path).read()
    m = re.search(r"Accuracy:\s*([0-9.]+)\s*%", txt)
    if m:
        return float(m.group(1))
    m = re.search(r"([0-9]+\.[0-9]+)", txt)
    return float(m.group(1)) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", required=True)
    ap.add_argument("--datasets", nargs="+", required=True)
    args = ap.parse_args()
    D, T = args.datasets, len(args.datasets)
    a = [[read_acc(os.path.join(args.results_dir, D[i], D[j], "evaluation_stats.txt")) if j <= i else None
          for j in range(T)] for i in range(T)]

    w = max(len(d) for d in D) + 2
    print("after \\ on".ljust(w) + "".join(d[:9].rjust(10) for d in D))
    for i in range(T):
        print(D[i].ljust(w) + "".join(("%10.2f" % a[i][j]) if a[i][j] is not None else "         -" for j in range(T)))

    done = [i for i in range(T) if all(a[i][j] is not None for j in range(i + 1))]
    last = max(done) if done else -1
    if last < 0:
        print("no complete rows yet")
        return
    n = last + 1
    mft = sum(a[i][i] for i in range(n)) / n
    mfn = sum(a[last][j] for j in range(n)) / n
    mta = sum(sum(a[i][j] for i in range(j, n)) / (n - j) for j in range(n)) / n
    print(f"\nover first {n}/{T} tasks:  MFT {mft:.2f}   MFN {mfn:.2f}   MTA {mta:.2f}")
    if n == T:
        for k, (f, fn, ta) in PAPER_2B.items():
            print(f"  paper {k:5s} (2B):   MFT {f:.2f}   MFN {fn:.2f}   MTA {ta:.2f}")


if __name__ == "__main__":
    main()

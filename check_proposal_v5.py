"""Reproduce the binary model in proposal_v5.md. Uses only the Python standard library."""
from itertools import combinations
from math import isclose

T, H = 4, 2
GROUPS = ("A", "B", "C", "D")
STEP = 0.05


def readout(mode, ell):
    if mode == "rising":
        return ell
    if mode == "flat":
        return 1.0
    if mode == "saturating":
        return ell * (5 - 2 * ell) / 3
    raise ValueError(mode)


def visual_gradient(mode, ell):
    return dict(zip(GROUPS, (0.08 * readout(mode, ell), 0.10, 0.096, 0.092)))


def reward(mode, ell, v):
    p = visual_gradient(mode, ell)
    value = 0.5 + 0.04 * ell + sum(p[g] * x for g, x in v.items())
    assert 0 <= value <= 1
    return value


def rollout_end(mode, groups):
    """Exact expected reward under normalized ascent in the analytic example."""
    ell, v = 0.0, {g: 0.0 for g in groups}
    for t in range(T + H):
        slope = {"rising": 1.0, "flat": 0.0, "saturating": (5 - 4 * ell) / 3}[mode]
        assert 0.04 + 0.08 * slope * v.get("A", 0.0) > 0
        if t >= T:
            p = visual_gradient(mode, ell)
            for g in groups:
                assert p[g] > 0
                v[g] += STEP
        ell += 0.25
    return reward(mode, ell, v)


def check(mode):
    p0 = visual_gradient(mode, 0.0)
    pT = visual_gradient(mode, T / 4)
    q = {g: STEP * pT[g] for g in GROUPS}
    s = {g: q[g] - STEP * abs(p0[g]) for g in GROUPS}
    f = {g: q[g] + (H / T) * s[g] for g in GROUPS}
    curves = {g: [STEP * visual_gradient(mode, t / 4)[g] for t in range(T + H + 1)]
              for g in GROUPS}
    curvature = {g: max(abs(z[t + 1] - 2 * z[t] + z[t - 1])
                        for t in range(1, T + H)) for g, z in curves.items()}
    baseline = rollout_end(mode, ())
    gain = {g: rollout_end(mode, (g,)) - baseline for g in GROUPS}
    for k in range(len(GROUPS) + 1):
        for mask in combinations(GROUPS, k):
            d = {g: STEP for g in mask}
            current = reward(mode, 1, d) - reward(mode, 1, {})
            # All coordinates of p0 are nonnegative, so +STEP is an initial maximizer.
            initial_best = reward(mode, 0, d) - reward(mode, 0, {})
            assert isclose(current - initial_best, sum(s[g] for g in mask), abs_tol=1e-12)
            actual = (rollout_end(mode, mask) - baseline) / H
            forecast = sum(f[g] for g in mask)
            # Here all terms of E(S) except curvature are exactly zero.
            bound = H * (T + H) / 2 * sum(curvature[g] for g in mask)
            assert abs(actual - forecast) <= bound + 1e-12
    late, history, best = (max(scores, key=scores.get) for scores in (q, f, gain))
    print(f"{mode:11s} late={late} forecast={history} best={best}")
    print("    group     q         s         f         gain after H")
    for g in GROUPS:
        print(f"      {g}     {q[g]:.6f}  {s[g]:.6f}  {f[g]:.6f}  {gain[g]:.6f}")
    return late, history, best


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so the mathematical assertions are active.")
    assert check("rising") == ("B", "A", "A")
    assert check("flat") == ("B", "B", "B")
    assert check("saturating") == ("B", "A", "B")
    print("All 48 mask/scenario checks passed. No VLM training was performed.")

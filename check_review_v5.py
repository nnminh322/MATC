"""Analytic checks for review_proposal_v5.md (standard library only).

Use python3 -B check_review_v5.py. All derivatives are of expected reward.
There is no VLM training, reward sampling or GSPO simulation here.
"""
from dataclasses import dataclass
from math import comb, copysign, isclose

GROUPS = "ABCD"
T, H = 4, 2
ZERO = (0.0,) * len(GROUPS)


@dataclass(frozen=True)
class Model:
    name: str
    curvature: tuple = ZERO
    coupling: float = 0.0

    def coeff(self, x, z):
        return (0.08 * x, 0.10, 0.096, 0.092 + self.coupling * z)

    def reward(self, v, x, z):
        j = 0.5 + 0.04 * x + sum(
            b * u - 0.5 * k * u * u
            for b, k, u in zip(self.coeff(x, z), self.curvature, v)
        )
        assert 0.0 < j < 1.0
        return j

    def grad(self, v, x, z):
        pv = tuple(b - k * u for b, k, u in zip(self.coeff(x, z), self.curvature, v))
        return pv, 0.04 + 0.08 * v[0], self.coupling * v[3]


BASE = Model("original")
BEND = Model("vision curvature", (0.8, 0.3, 0.3, 0.0))
CROSS = Model("text feedback", coupling=0.4)


def step(g, text, mode):
    if mode == "sign":
        return copysign(0.25 if text else 0.05, g) if g else 0.0
    if mode == "gradient":
        return (6.25 if text else 0.5) * g
    raise ValueError(mode)


def run(model, group, mode):
    """Run simultaneous ascent. group=None continues the Text-only path."""
    v, x, z = list(ZERO), 0.0, 0.0
    trace = []
    for i in range(T + H + 1):
        pv, px, pz = model.grad(v, x, z)
        trace.append((model.reward(v, x, z), pv, x, z))
        if i == T + H:
            break
        if i >= T and group is not None:
            v[group] += step(pv[group], False, mode)
        x += step(px, True, mode)
        z += step(pz, True, mode)
    return trace


def by_score(score):
    return sorted((i for i in range(4) if score[i] > 0),
                  key=lambda i: (-score[i], i))


def check(mode):
    reference = run(BASE, None, mode)
    p0, pT = reference[0][1], reference[T][1]
    d = [step(p, False, mode) for p in pT]
    q = [p * u for p, u in zip(pT, d)]
    s = [a - abs(u * b) for a, u, b in zip(q, d, p0)]
    f = [a + (H / T) * b for a, b in zip(q, s)]
    late = by_score(q)[:3]
    # Mirror V5 §5.3 for one open Vision group. Deduplicate, then backfill by q.
    v5 = list(dict.fromkeys(by_score(q)[:1] + by_score(f)[:1]
                            + by_score(s)[:1] + by_score(q)))[:3]
    label = lambda ids: "".join(GROUPS[i] for i in ids)
    print(f"\n{mode}: V5={label(v5)}, late={label(late)}")
    assert set(v5) == {0, 1, 2} and set(late) == {1, 2, 3}
    print("group           q         s         f")
    for i, g in enumerate(GROUPS):
        print(f"{g:12s} {q[i]:.7f} {s[i]:.7f} {f[i]:.7f}")
    print("model                  A         B         C         D       V5  late")
    for model in (BASE, BEND, CROSS):
        assert run(model, None, mode) == reference
        # For CROSS even arbitrary frozen-Text probes with z=0 match BASE.
        for t in range(T + H + 1):
            for i in range(4):
                v = list(ZERO)
                v[i] = d[i]
                assert BASE.reward(v, t / 4, 0) == CROSS.reward(v, t / 4, 0)
        paths = [run(model, i, mode) for i in range(4)]
        gains = [path[-1][0] - reference[-1][0] for path in paths]
        wins = [max(ids, key=gains.__getitem__) for ids in (v5, late)]
        assert min(gains) > 0  # The reference option in each list has zero gain.
        print(f"{model.name:16s}", *(f"{g:.7f}" for g in gains),
              "      ".join(GROUPS[i] for i in wins))
        if model == BASE:
            assert wins == [0, 1]
        if model == CROSS:
            assert wins == [0, 3]
        if mode == "sign":
            expected = {
                BASE: (0.012, 0.010, 0.0096, 0.0092),
                BEND: (0.008, 0.0085, 0.0081, 0.0092),
                CROSS: (0.012, 0.010, 0.0096, 0.0192),
            }[model]
            assert all(isclose(a, b, abs_tol=1e-12) for a, b in zip(gains, expected))
            if model == BEND:
                assert wins == [1, 3]
                assert all(isclose(r[1][0], p) for r, p in zip(paths[0][T:], (0.08, 0.06, 0.04)))
            if model == CROSS:
                assert paths[3][-1][3] == 0.25
        elif model == CROSS:
            assert isclose(gains[0], 0.011744) and isclose(gains[3], 0.012696)


def check_gspo():
    """Two on-policy sign steps, given a mixed first group; exact last-group average."""
    n = 8
    print("\nConditional on a mixed group at T, fresh 8-way GSPO at step two:")
    for model in (BASE, BEND, CROSS):
        rewards = []
        for g in (None, 0, 1, 2, 3):
            path = run(model, g, "sign")
            before, after = path[-2][0], path[-1][0]
            expected = 0.0
            for k in range(n + 1):
                fraction = k / n
                std = (fraction * (1 - fraction)) ** 0.5
                if std:
                    # Factor multiplying grad J at the on-policy point.
                    factor = (fraction * (1 - fraction) / before
                              + (1 - fraction) * fraction / (1 - before)) / std
                    assert isclose(factor, std / (before * (1 - before)))
                prob = comb(n, k) * before**k * (1 - before)**(n-k)
                expected += prob * (after if std else before)
            rewards.append(expected)
        gains = [x - rewards[0] for x in rewards[1:]]
        print(f"{model.name:16s}", *(f"{g:.8f}" for g in gains))
        if model == CROSS:
            # Even a perfect selector among the three V5 endpoints cannot reach
            # the expected reward of D alone. No independence across arms needed.
            upper = max(r[0] for i in (None, 0, 1, 2)
                        for r in run(model, i, "sign")[-2:])
            assert rewards[4] > upper
            print(f"D expected reward {rewards[4]:.8f} > V5 upper bound {upper:.8f}")


def check_expansion():
    """Check the two pure second-order residuals with equal, small learning rates."""
    print("\nSecond-order residuals for exact gradient ascent at x_T=1:")
    for model, group in ((BASE, 0), (BEND, 1)):
        expected = (H - 1) * 0.08 * 0.08 * 0.04 if group == 0 else -(H - 0.5) * 0.3 * 0.1**2
        for eta in (0.01, 0.001):
            # Warm-up from x0 to 1 with v=0. Same x_T for each learning rate.
            p0 = model.coeff(1 - T * eta * 0.04, 0)[group]
            pt = model.coeff(1, 0)[group]
            f = eta * pt * (pt + H / T * (pt - p0))
            v, x = list(ZERO), 1.0
            for _ in range(H):
                pv, px, _ = model.grad(v, x, 0.0)
                x += eta * px
                v[group] += eta * pv[group]
            value = (model.reward(v, x, 0) - model.reward(ZERO, 1 + H * eta * 0.04, 0)) / H
            scaled = (value - f) / eta**2
            print(f"{GROUPS[group]} eta={eta}: residual/eta^2={scaled:.9f}, limit={expected:.9f}")
            assert abs(scaled - expected) < 0.001 * eta


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable the checks.")
    check("sign")
    check("gradient")
    check_gspo()
    check_expansion()
    print("\nAll checks passed.")

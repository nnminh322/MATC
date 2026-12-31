"""Exact, deterministic counterexample for the delayed screen in proposal_v6.md.

One Text slot x and one two-coordinate Vision slot y. Each cell below
restricts the same bilinear objective to the two active slots.
Only the Python standard library is needed. No VLM training is involved.
"""
from fractions import Fraction as F
from itertools import product


ZERO = (F(0), F(0))
K = {"0": ZERO, "A": (F(1), F(0)), "B": (F(0), F(9, 5)),
     "C": (F(-2), F(7, 5))}


def dot(u, v):
    return sum(a*b for a, b in zip(u, v))


def cell(eta, vision, text, horizon, delay=None):
    """Return final expected reward and the last Q for a delayed probe."""
    a = F(1) if text else 1 + eta**2 / 4
    b = (eta if vision != "0" else 2*eta, F(0))
    k = K[vision] if text else ZERO

    def reward(x, y):
        value = F(1, 2) + a*x + dot(b, y) + x*dot(k, y)
        assert 0 < value < 1
        return value

    x, y, q = F(0), ZERO, None
    for t in range(horizon):
        # Both proposals use the state BEFORE either update.
        dx = eta * (a + dot(k, y))
        dy = tuple(eta * (u + x*w) for u, w in zip(b, k))
        next_x = x + dx
        next_y = tuple(u+v for u, v in zip(y, dy))
        if delay == "V":
            if t == 0:
                next_y = y
            else:
                p = tuple(u + next_x*w for u, w in zip(b, k))
                q = dot(p, dy)
                assert q == reward(next_x, next_y) - reward(next_x, y)
        elif delay == "T":
            if t == 0:
                next_x = x
            else:
                q = (a + dot(k, next_y)) * dx
                assert q == reward(next_x, next_y) - reward(x, next_y)
        x, y = next_x, next_y
        reward(x, y)
    return reward(x, y), q


def contrast(f, v):
    return f[v, 1] - f[v, 0] - f["0", 1] + f["0", 0]


def check(eta):
    cells = list(product(K, (0, 1)))
    candidates = "ABC"
    scores = {}
    for receiver in ("V", "T"):
        q = {pair: cell(eta, *pair, 2, receiver)[1] for pair in cells}
        scores[receiver] = {v: contrast(q, v)/eta**3 for v in candidates}
    screen = {v: max(scores["V"][v], scores["T"][v]) for v in candidates}
    for v in candidates:
        a = K[v][0]
        assert scores["V"][v] == 3*a + 2*dot(K[v], K[v])
        assert scores["T"][v] == 3*a + 2*eta**2*a**2
    nominee = max(screen, key=screen.get)
    assert nominee == "B"
    for h, best in ((2, "A"), (3, "B"), (4, "C")):
        u = {pair: cell(eta, *pair, h)[0] for pair in cells}
        interaction = {v: contrast(u, v)/eta**3 for v in candidates}
        gain = {v: (u[v, 1]-u["0", 0])/eta**3 for v in candidates}
        assert len({interaction[v]-gain[v] for v in candidates}) == 1
        assert all(u[v, 0] < u["0", 0] for v in candidates)
        assert u["0", 1] < u["0", 0]
        assert max(interaction, key=interaction.get) == best
        assert max(u, key=u.get) == (best, 1)
        confirmed = max(product(("0", nominee), (0, 1)), key=u.get)
        assert confirmed == (("0", 0) if h == 2 else ("B", 1))
        if eta == F(1, 20):
            print(f"H={h}, nominee={nominee}, confirmed={confirmed}, best={best}")
            for v in candidates:
                vals = scores["V"][v], scores["T"][v], interaction[v], gain[v]
                print(v, " ".join(f"{float(z):.6f}" for z in vals))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable checks.")
    print("All contrasts divided by eta^3. Columns: T->V, V->T, I_H, gain")
    for step in (F(1, 20), F(1, 100), F(1, 1000)):
        check(step)
    print("All exact checks passed at eta = 0.05, 0.01, 0.001.")

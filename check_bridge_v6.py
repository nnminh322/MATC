"""Check the directional bridge in proposal_v6.md with exact arithmetic.

Quadratic expected reward, one shared coordinate and two options in each
branch. All five coordinates start at zero. No sampling or VLM training.
"""
from fractions import Fraction as F
from itertools import product

# Order: common core, V0, V1, L0, L1. P is diagonal and positive.
P = (F(1), F(3, 2), F(1, 2), F(1), F(5, 4))
K = (
    (1, 1, -1, 1, 0),
    (1, -1, 0, 2, -1),
    (-1, 0, 1, 1, 2),
    (1, 2, 1, 0, 1),
    (0, -1, 2, 1, -1),
)
ZERO = (F(0),) * len(P)
CELLS = tuple(product((0, 1), repeat=2))


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def delta(table):
    return table[1, 1] - table[0, 1] - table[1, 0] + table[0, 0]


def run(eta, receivers, senders, weak):
    p = [F(1, 2), F(1), F(3, 4), F(1, 2), F(1)]
    b = (F(2, 3), -F(1, 2)) if weak else (F(0), F(0))
    for j, r in enumerate(receivers):
        p[r] = eta*b[j]

    def grad(z):
        return tuple(a + dot(row, z) for a, row in zip(p, K))

    def step(z, active):
        g = grad(z)
        return tuple(x + eta*P[k]*g[k] if k in active else x
                     for k, x in enumerate(z))

    def reward(z):
        value = F(1, 2) + (dot(p, z) + dot(grad(z), z))/2
        assert 0 < value < 1
        return value

    align, energy, q = {}, {}, {}
    joint = {h: {} for h in (2, 3, 4)}
    for j, i in CELLS:
        r, s = receivers[j], senders[i]
        source = (0, s)
        c = sum(K[r][k]*P[k]*p[k] for k in source)
        align[j, i] = b[j]*P[r]*c
        energy[j, i] = c*P[r]*c
        z1 = step(ZERO, source)
        z2 = step(z1, source)
        q[j, i] = grad(z2)[r] * (step(z1, (r,))[r] - z1[r])

        z = ZERO
        for h in range(1, 5):
            z = step(z, (0, s, r))
            if h in joint:
                joint[h][j, i] = reward(z)
            if not weak and h == 2:
                assert z == z2[:r] + (step(z1, (r,))[r],) + z2[r+1:]

    a, d, screen = delta(align), delta(energy), delta(q)
    assert d != 0 and (a != 0) == weak
    errors = {"screen": screen - eta**3*(3*a + 2*d)}
    for h, values in joint.items():
        interaction = delta(values)
        scale = F(h*(2*h-1), 3)
        errors[f"joint{h}"] = interaction - eta**3*scale*(3*a + (h-1)*d)
        # Keep signed residuals, which are polynomials of degree at most 10.
        transfer = interaction/scale - screen
        errors[f"transfer{h}"] = transfer - eta**3*(h-3)*d
        if not weak:
            factor = scale*(h-1)/2
            errors[f"zero{h}"] = interaction - factor*screen
        if h == 3:
            errors["I3-5R"] = interaction - 5*screen
    return errors


def main():
    assert all(K[i][j] == K[j][i] for i, j in product(range(5), repeat=2))
    for label, receivers, senders in (("L->V", (1, 2), (3, 4)),
                                       ("V->L", (3, 4), (1, 2))):
        for weak in (False, True):
            # z_h has degree <= h+1 in eta, and reward has degree <= 2h+2.
            # A residual is divisible by eta^4 iff its quotient at 11 distinct
            # nonzero nodes agrees with a polynomial of degree <= 6.
            nodes = [F(n, 1000) for n in range(1, 12)]
            rows = [run(eta, receivers, senders, weak) for eta in nodes]
            for k in rows[0]:
                diffs = [row[k]/eta**4 for row, eta in zip(rows, nodes)]
                for _ in range(7):
                    diffs = [u-v for u, v in zip(diffs[1:], diffs)]
                assert not any(diffs), (label, weak, k, diffs)
            print(label, "near zero" if weak else "zero",
                  "all residuals vanish through order 3")
    print("All directional bridge checks passed.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable checks.")
    main()

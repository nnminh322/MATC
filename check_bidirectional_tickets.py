"""Exact, CPU-only checks for bidirectional_tickets.md. No VLM training."""
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product
from math import isclose, exp, sin
from check_review_v5 import BASE, BEND, CROSS, GROUPS, ZERO, run, step


def sign(a):
    return (a > 0) - (a < 0)


@dataclass(frozen=True)
class Example:
    gamma: float
    delta: float
    alpha: float = .04
    beta: float = .092

    def reward(self, state):
        a, d, x, z = state
        p = .5 + self.alpha*x + self.beta*d + self.gamma*x*a + self.delta*d*z
        assert 0 < p < 1
        return p

    def gradient(self, state):
        a, d, x, z = state
        return self.gamma*x, self.beta + self.delta*z, self.alpha + self.gamma*a, self.delta*d

    def update(self, state, mask):
        return tuple(u + (.05 if i < 2 else .25)*sign(g)*(i in mask)
                     for i, (u, g) in enumerate(zip(state, self.gradient(state))))

    def train(self, mask, steps=2):
        state = ZERO
        for _ in range(steps):
            state = self.update(state, mask)
        return self.reward(state)

    def screen(self, source, target):
        # The target has zero initial gradient. One step opens it, then allow
        # both to update simultaneously. Score it at the source-only endpoint.
        assert self.gradient(ZERO)[target] == 0
        first = self.update(ZERO, {source})
        base = self.update(first, {source})
        joint = self.update(first, {source, target})
        delta = joint[target] - base[target]
        score = self.gradient(base)[target] * delta
        direct = self.reward(joint) - self.reward(base)
        assert isclose(score, direct, abs_tol=1e-13)
        assert isclose(self.train({source, target}), self.reward(joint))
        return score


def both_directions():
    print("Exactly one Vision and one Text slot. Values are expected reward increments.")
    masks = [(0, 2), (0, 3), (1, 2), (1, 3)]
    names = ["A+x", "A+z", "D+x", "D+z"]
    for model, best in [(Example(.08, .4), 2), (Example(.50, .4), 0),
                        (Example(.08, 1.0), 3), (Example(.08, .4, 0., 0.), None)]:
        assert model.gradient(ZERO) == (0., model.beta, model.alpha, 0.)
        actual = [model.train(m) - .5 for m in masks]
        tx, vt = model.screen(2, 0), model.screen(1, 3)
        if best is None:
            assert all(x == 0 for x in actual)
        else:
            assert max(range(4), key=actual.__getitem__) == best
        print(f"gamma={model.gamma:.2f}, delta={model.delta:.2f} |",
              *(f"{n}: {v:.5f}" for n, v in zip(names, actual)),
              f"| x->A={tx:.5f} D->z={vt:.5f}", "stationary" if best is None else names[best])


def previous_examples():
    # V4 rotation: the best isotropic probe's norm is unchanged. The real
    # output responds. The orientation example uses one step of exact ascent.
    sigmoid = lambda s: 1 / (1 + exp(-s))
    gains = [sigmoid(b*b/4) - .5 for b in (.2, 1.)]
    assert gains[1] > gains[0] and sigmoid(sin(.1)) > .5
    print("V4: orientation gains", gains, "rotation gain", sigmoid(sin(.1)) - .5)
    # V5 starts after the original common warm-up, retaining x, with z
    # independently selectable. For each candidate inspect the price of
    # adding z, then re-run the true two-step procedure with z enabled.
    for model, best in [(BASE, "A"), (BEND, "D"), (CROSS, "D")]:
        baseline = run(model, None, "sign")[-1][0]
        gains, responses = [], []
        for i in range(4):
            v = list(ZERO)
            x, z = 1., 0.
            for _ in range(2):
                pv, px, pz = model.grad(v, x, z)
                v[i] += step(pv[i], False, "sign")
                x += step(px, True, "sign")
            score = model.grad(v, x, z)[2] * step(pz, True, "sign")
            joint = run(model, i, "sign")[-1][0]
            assert isclose(score, joint - model.reward(v, x, z), abs_tol=1e-12)
            responses.append(score)
            gains.append(joint - baseline)
        assert GROUPS[max(range(4), key=gains.__getitem__)] == best
        assert isclose(responses[3], .0100 if model == CROSS else 0.)
        print(f"V5 {model.name}: gains", [round(g, 6) for g in gains],
              f"winner={best}, D->z={responses[3]:.5f}")


def cubic_term():
    # J(u,v)=1/2 + u + u*v. Only u has a nonzero initial gradient.
    # Exact rational arithmetic also checks H>2, where v feeds back into u.
    for h in (1, 2, 3, 5, 8):
        predicted = F(h*(h-1)*(2*h-1), 3)
        values = []
        for n in (100, 1000, 10000):
            eta = F(1, n)
            u, v = F(0), F(0)
            for _ in range(h):
                u, v = u + eta*(1 + v), v + eta*u
            assert 0 < F(1, 2) + u + u*v < 1
            gain = u + u*v - h*eta
            values.append(float(gain / eta**3))
        assert isclose(values[-1], float(predicted), rel_tol=1e-6, abs_tol=1e-10)
        print(f"H={h}: expected coefficient={float(predicted):g}, estimated={values[-1]:.8f}")


def weak_gradient():
    for h, n in product((2, 3, 5), (100, 1000, 10000)):
        eta, b = F(1, n), F(-2, 5)
        x, y = F(0), F(0)
        for _ in range(h):
            x, y = x + eta * (1 + y), y + eta * (eta * b + x)
        gap = x + eta * b * y + x * y - h * eta
        leading = h * b**2 + h * (2*h-1) * b + F(h*(h-1)*(2*h-1), 3)
        if n == 10000:
            assert abs(gap/eta**3 - leading) < F(1, 100000)
        if h == 2:
            assert gap == -F(2,25) * (eta**3 + eta**5)
    print("Weak-gradient sign reversal and finite-horizon coefficients checked.")


def paired_swaps():
    # Uniform signs on fixed-cost alternatives. Include a nonlinear
    # response to demonstrate that paired measurement gives the conditional
    # mean contrast without requiring an additive model.
    y = lambda s: .10 + .020*s[0] - .030*s[1] + .015*s[0]*s[2] + .010*s[0]*s[1]*s[2]
    runs = list(product((-1, 1), repeat=3))
    for i in range(3):
        estimate = sum(s[i]*(y(s) - y(tuple(-z for z in s))) for s in runs)/len(runs)
        direct = sum(2*s[i]*y(s) for s in runs)/len(runs)
        assert isclose(estimate, direct, abs_tol=1e-13)
    print("Paired-swap identities checked for 3 slots and all 8 assignments.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so the checks are active.")
    both_directions()
    previous_examples()
    cubic_term()
    weak_gradient()
    paired_swaps()

"""Reproduce the fixed-budget counterexamples in proposal_v6.md.

Only the Python standard library is needed. Scores are exact expectations in
a local, binary model. This does not simulate GSPO or train a VLM.
"""
from fractions import Fraction as F
from itertools import product


def example(n, hidden_v, hidden_l, interaction, reverse):
    # 0 is the original slot in each branch, 1..n are alternatives.
    # The hidden pair is unknown to the screener.
    def derivatives(v, l):
        gv = [F(5, 100)] + [F(3 if reverse else 0, 100)] * n
        gl = [F(4, 100)] + [F(0 if reverse else 3, 100)] * n
        gv[hidden_v] += interaction * l[hidden_l]
        gl[hidden_l] += interaction * v[hidden_v]
        return gv, gl

    def reward(v, l):
        a, b = derivatives([0]*(n+1), [0]*(n+1))
        out = (F(1, 2) + sum(x*y for x, y in zip(a, v)) +
               sum(x*y for x, y in zip(b, l)) + interaction*v[hidden_v]*l[hidden_l])
        assert 0 < out < 1
        return out

    def step(x):
        return F((x > 0) - (x < 0), 10)

    def train(i, j):
        v, l = [F(0)]*(n+1), [F(0)]*(n+1)
        for _ in range(2):
            gv, gl = derivatives(v, l)
            v[i] += step(gv[i])
            l[j] += step(gl[j])
        return reward(v, l) - F(1, 2)

    def scores(donor, from_vision):
        v, l = [F(0)]*(n+1), [F(0)]*(n+1)
        source = v if from_vision else l
        di, ri = (0, 1) if from_vision else (1, 0)
        source[donor] += step(derivatives(v, l)[di][donor])
        g1 = derivatives(v, l)
        receiver_steps = [step(x) for x in g1[ri]]
        source[donor] += step(g1[di][donor])
        p2 = derivatives(v, l)[ri]
        return [p*u for p, u in zip(p2, receiver_steps)]

    def screen():
        out = {}
        for from_v in (True, False):
            old = scores(0, from_v)
            for d in range(1, n+1):
                q = scores(d, from_v)
                for r in range(1, n+1):
                    index = (d, r) if from_v else (r, d)
                    delta = (q[r]-q[0]) - (old[r]-old[0])
                    out[index] = max(out.get(index, F(0)), delta)
        return out

    def run():
        predicted = screen()
        i, j = max(predicted, key=predicted.get)
        arms = [(0, 0), (i, 0), (0, j), (i, j)]
        values = [train(*p) for p in arms]
        winner = arms[values.index(max(values))]
        oracle = max(product(range(n+1), repeat=2), key=lambda p: train(*p))
        assert (i, j) == (hidden_v, hidden_l)
        assert winner == oracle
        assert predicted[i, j] == interaction * F(2, 100)
        original, v_only, l_only, both = values
        cost = (original - v_only) + (original - l_only)
        joint_effect = both - v_only - l_only + original
        assert cost == F(12, 1000)
        # The equality with the screening score is specific to this example.
        assert joint_effect == predicted[i, j]
        assert both - original == joint_effect - cost
        assert (both > original) == (joint_effect > cost)
        assert train(i, 0) < train(0, 0) and train(0, j) < train(0, 0)
        # Every point reached by tuning only the original x and l slots
        # has identical partial derivatives w.r.t. the unselected slots.
        assert derivatives([F(1, 5)] + [0]*n, [F(1, 5)] + [0]*n) == derivatives([0]*(n+1), [0]*(n+1))
        return winner, values, predicted[i, j]

    return run()


def main():
    trials = 0
    n = 4
    for reverse, c in product((False, True), (F(1, 10), F(9, 10))):
        for i, j in product(range(1, n+1), repeat=2):
            winner, values, score = example(n, i, j, c, reverse)
            assert winner == ((0, 0) if c == F(1, 10) else (i, j))
            trials += 1
        print(f"direction={'V->L' if reverse else 'L->V'}; k={float(c)}; "
              f"four gains={[float(a) for a in values]}; contrast={float(score):.3f}")
    print(f"{trials} configurations, {(n+1)**2} pairs per oracle search. All assertions passed.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions by running without -O.")
    main()

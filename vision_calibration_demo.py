"""Small falsification test for selecting groups by a change in probe accuracy.

Run: python3 vision_calibration_demo.py  (NumPy and scikit-learn).
Uses the bundled sklearn digits. No MRCL data, no trained VLM, no RL.
The mock encoder has two gated feature groups. Only the data generator knows
which digit each question asks for. Each run has a single constant question,
so including its embedding in the linear probe would just add an intercept.
The mock answer policy ignores both groups, so its gradient to them is zero.
This deliberately easy case tests whether an intervention can expose signal
that a frozen-feature probe or an output gradient would miss.
"""
import numpy as np
from sklearn.datasets import load_digits

SEEDS = 20
STEP = 0.25
MIN_GAIN = 0.05  # illustrative abstention rule, not a statistical test


def make_split(images, labels, ids, rng):
    # Pair only after splitting, so a digit never occurs in another split.
    pair = ids[:2 * (len(ids) // 2)].reshape(-1, 2)
    return images[pair], labels[pair]


def encode(images, gates):
    # The base representation always contains the ink mass of both digits.
    # Each gate can transmit more detail about its own digit.
    ink = images.mean(axis=2)
    details = (images - ink[:, :, None]) * gates[None, :, None]
    return np.column_stack([ink, details.reshape(len(images), -1)])


def probe_accuracy(train, val, gates):
    x, y = train
    # Ridge classifier, unpenalized intercept, alpha=1, fixed across trials.
    z = encode(x, gates)
    mean = z.mean(axis=0)
    z = z - mean
    targets = np.eye(10)[y]
    prior = targets.mean(axis=0)
    gram = np.einsum('ij,ik->jk', z, z) + np.eye(z.shape[1])
    rhs = np.einsum('ij,ik->jk', z, targets - prior)
    weights = np.linalg.solve(gram, rhs)
    scores = np.einsum('ij,jk->ik', encode(val[0], gates) - mean, weights) + prior
    assert np.isfinite(scores).all()
    return float((scores.argmax(axis=1) == val[1]).mean())


def calibrate(train, val, anchor):
    # No question index, region, answer parser or annotation rule enters here.
    base = probe_accuracy(train, val, anchor)
    gains = np.empty(len(anchor))
    for j, unit in enumerate(np.eye(len(anchor))):
        # Average sign changes, no best-sign selection on validation data.
        scores = [probe_accuracy(train, val, anchor + s * STEP * unit)
                  for s in (-1, 1)]
        gains[j] = np.mean(scores) - base
    pick = int(np.argmax(gains)) if gains.max() >= MIN_GAIN else -1
    return gains, pick


def run():
    x, y = load_digits(return_X_y=True)
    x = x / 16.
    print('validation gains in percentage points, then choices (G1, G2, abstain)')
    results = {}
    for seed in range(SEEDS):
        rng = np.random.default_rng(seed + 300)
        indices = np.split(rng.permutation(len(x)), [1100])
        pairs = [make_split(x, y, ids, rng) for ids in indices]
        # Every condition uses the same paired images.
        for name, col, anchor in [
            ('ask left', 0, [0., 0.]), ('ask right', 1, [0., 0.]),
            ('ask left, already visible', 0, [1., 0.]),
            ('shuffled target', None, [0., 0.])]:
            data = [(img, lab[:, col] if col is not None else rng.permutation(lab[:, 0]))
                    for img, lab in pairs]
            gain, pick = calibrate(*data, np.array(anchor))
            results.setdefault(name, []).append([*gain, pick])
    for name, values in results.items():
        measures = np.array(values)
        gains = 100 * measures[:, :2].mean(axis=0)
        votes = [int((measures[:, 2] == j).sum()) for j in (0, 1, -1)]
        print(f'{name:30} {gains[0]:7.2f} {gains[1]:7.2f}     {votes}')


if __name__ == '__main__':
    run()

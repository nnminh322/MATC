"""Fit-only choices. The original calibration and Fisher passes use none of these."""

KERNELS = {
    "standard": (),
    "sparse": ("sparse",),
    "checkpoint": ("checkpoint",),
    "padding": ("padding",),
    "sparse-checkpoint": ("sparse", "checkpoint"),
    "sparse-padding": ("sparse", "padding"),
    "checkpoint-padding": ("checkpoint", "padding"),
    "combined": ("sparse", "checkpoint", "padding"),
}


def layout(groups, q, a):
    return sum(
        len(ids) * (max(q[i] for i in ids) + max(a[i] for i in ids)) for ids in groups
    )


def plan(q, a, batch_size, cap, bucket, tight=False):
    """Keep both padding maxima under the joint token cap, except a lone long row."""
    order = list(range(len(q)))
    if bucket:
        order.sort(key=a.__getitem__)
    best = []
    chunk = []
    mq = ma = 0
    for i in order:
        width = max(mq, q[i]) + max(ma, a[i])
        if chunk and (
            len(chunk) == batch_size or (cap and width * (len(chunk) + 1) > cap)
        ):
            best.append(chunk)
            chunk = []
            mq = ma = 0
        chunk.append(i)
        mq, ma = max(mq, q[i]), max(ma, a[i])
    if chunk:
        best.append(chunk)
    if not tight or len(best) < 2:
        return best
    # Shortest paths through possible cut positions, counting batches too.
    # Try a few orderings to keep similar prompts AND answers together.
    # Retain the legacy order on a tie. No extra microbatches or padding.
    best_cost = layout(best, q, a)
    n = len(q)
    limit = len(best)
    orders = [
        order,
        sorted(order, key=lambda i: (a[i] // 128, q[i])),
        sorted(order, key=lambda i: (q[i] // 128, a[i])),
        sorted(order, key=lambda i: q[i] + a[i]),
    ]
    for seq in orders:
        dp = [{} for _ in range(n + 1)]
        dp[0][0] = (0, None)
        for end in range(1, n + 1):
            mq = ma = 0
            for start in range(end - 1, max(-1, end - batch_size - 1), -1):
                i = seq[start]
                mq, ma = max(mq, q[i]), max(ma, a[i])
                cost = (end - start) * (mq + ma)
                if cap and cost > cap and end - start > 1:
                    break
                for count, (prev, _) in dp[start].items():
                    k = count + 1
                    if k > limit or (limit - k) * batch_size < n - end:
                        continue
                    if prev + cost < dp[end].get(k, (best_cost, None))[0]:
                        dp[end][k] = (prev + cost, start)
        if dp[n]:
            count = min(dp[n], key=lambda k: dp[n][k][0])
            best_cost = dp[n][count][0]
            chunks = []
            end = n
            while count:
                start = dp[end][count][1]
                chunks.append(seq[start:end])
                end, count = start, count - 1
            best = chunks[::-1]
    return best


def saved_layers(positions, count, sparse):
    # Qwen3-VL-4B BF16. A planning allowance, not a hard VRAM limit.
    # Avoid retaining the entire graph on long batches. Sliced text dW
    # frees several GiB when the optimizer spans the decoder.
    budget = (10 if sparse else 6) * 2**30
    return min(count, budget // (positions * 224 * 1024))

"""NumPy sanity checks for MiniMax-H3 routing ideas. Run with python3 h3_route_checks.py.

All data are synthetic. These are row-level reference algorithms, not GPU kernels.
The cube test starts at *already rounded* pooled scores and uses the layout of
sgl-project/sglang@4b329482, cube_sparse_attn/mask.py. It compares valid block
IDs and counts, excluding the unused padded suffix. The Top-p test specifies
an uncapped selector, not CubeSA's approximate sampled-and-capped algorithm.
"""
import numpy as np


def cube_sorted_reference(scores, allowed, base, counts, k):
    """Stable descending semantic score order, then ascending physical IDs."""
    ids = np.flatnonzero(allowed)
    winners = ids[np.argsort(-scores[ids], kind="stable")[:k]]
    physical_to_label = np.repeat(np.arange(counts.size), counts)
    static_ids = np.flatnonzero(base[physical_to_label])
    extra_ids = [np.flatnonzero(physical_to_label == j) for j in winners if not base[j]]
    return np.sort(np.concatenate([static_ids] + extra_ids))


def cube_select_scan(scores, allowed, base, counts, k):
    """Selection and integer scans. All input scores on valid labels are finite."""
    valid = scores[allowed]
    assert 0 <= k <= len(valid)
    selected = np.zeros_like(allowed)
    if k:
        i = len(valid) - k
        tau = np.partition(valid, i)[i]
        above = allowed & (scores > tau)
        tied = allowed & (scores == tau)
        remaining = k - np.count_nonzero(above)
        selected = above | (tied & (np.cumsum(tied) <= remaining))
    # Union *after* selection. A self-block can consume a top-k slot.
    widths = (selected | base) * counts
    starts = np.cumsum(counts) - counts
    dst = np.cumsum(widths) - widths
    # Vectorized equivalent of emitting physical ID starts[j]+t at dst[j]+t
    # for every t in [0, widths[j]). The starts are request-static.
    return np.arange(widths.sum()) + np.repeat(starts - dst, widths)


def check_cube(rng, repetitions=4096):
    for r in range(repetitions):
        n = int(rng.choice([1, 2, 17, 65, 257, 513, 1188, 2049]))
        counts = rng.choice([1, 2, 3, 4], size=n, p=[0.88, 0.09, 0.02, 0.01])
        # Exercise all ties, quantized scores with frequent ties, and continuous scores.
        scores = rng.standard_normal(n)
        if r % 4 == 0:
            scores.fill(0)
            scores[::2] = -0.0
        elif r % 4 != 3:
            scores = np.round(scores * 4)
        in_sample = rng.random(n) < 0.9
        video = rng.random(n) < 0.85
        q = int(rng.integers(n))
        in_sample[q] = True
        allowed = in_sample & video & video[q]
        base = in_sample & (~video | ~video[q])
        base[q] = True
        n_valid = int(allowed.sum())
        ratio = rng.choice([0.05, 0.1, 0.25, 0.5, 0.8, 1.0])
        k = min(n_valid, max(1, int(ratio * n_valid)))
        expected = cube_sorted_reference(scores, allowed, base, counts, k)
        actual = cube_select_scan(scores, allowed, base, counts, k)
        np.testing.assert_array_equal(actual, expected)
    print(f"Cube routing: {repetitions} rows matched stable sort + expansion + ID sort")


def mass_prefix(weights, ids, needed):
    """Oracle, or refinement inside one band. Break ties by ascending key ID."""
    order = ids[np.lexsort((ids, -weights[ids]))]
    stop = np.searchsorted(np.cumsum(weights[order]), needed, side="left")
    assert stop < len(order)
    return order[:stop + 1]


def check_mass(rng, repetitions=4096):
    # Scores s = m log(2) so exp(s) is integer. Avoid a floating-point
    # reduction-order effect when testing the mathematical selection property.
    hits = 0
    for r in range(repetitions):
        n = int(rng.choice([8, 67, 257, 2049, 8192]))
        exponents = rng.integers(0, 1 if r % 13 == 0 else 25, size=n, dtype=np.int64)
        weights = np.left_shift(np.int64(1), exponents)
        ids = np.arange(n)
        p_percent = int(rng.choice([1, 25, 50, 80, 90, 95, 100]))
        needed = (int(weights.sum()) * p_percent + 99) // 100
        truth = mass_prefix(weights, ids, needed)
        # Arbitrary guesses intentionally exercise both recovery and success.
        lo, hi = np.sort(rng.integers(-1, 26, size=2))
        high = ids[exponents > hi]
        band = ids[(exponents >= lo) & (exponents <= hi)]
        remaining = needed - weights[high].sum()
        if 0 < remaining <= weights[band].sum():
            tail = mass_prefix(weights, band, remaining)
            picked = np.concatenate([high, tail])
            hits += 1
        else:
            picked = mass_prefix(weights, ids, needed)
        np.testing.assert_array_equal(np.sort(picked), np.sort(truth))
    assert 0 < hits < repetitions
    print(f"Top-p: {hits} bracketed rows matched the oracle, {repetitions-hits} forced recoveries")


def check_pv(rng, repetitions=1024):
    # Bound the error of replacing a block's values by its mean without
    # dropping its probability mass or changing the global softmax denominator.
    for r in range(repetitions):
        n = int(rng.choice([4, 16, 64, 128]))
        logits = rng.normal(size=(8, n)) * rng.choice([0, 0.1, 1, 3])
        a = np.exp(logits - logits.max())
        p = a / a.sum()
        values = rng.normal(size=(8, n, 32))
        mean = values.mean(axis=1, keepdims=True)
        mass = p.sum(axis=1)
        exact = np.einsum("bi,bid->bd", p, values)
        approx = mass[:, None] * mean[:, 0, :]
        radius = np.linalg.norm(values - mean, axis=(1, 2))
        bound = radius * np.sqrt(np.maximum(0, mass * (p.max(axis=1) - mass / n)))
        err = np.linalg.norm(exact - approx, axis=1)
        assert np.all(err <= bound + 1e-12)
    print(f"PV mean approximation: {8*repetitions} block errors below the bound (+1e-12 tolerance)")


def pv_budgeted(logits, values, eps):
    """Softmax over all keys, with a running absolute error budget per query.

    logits [query, block, key], values [block, key, channel]. Use a single
    decision per tile. The scalar debt and the softmax sum use the same scale.
    This reference simulates the decision, not the GPU memory access pattern.
    """
    queries, blocks, n = logits.shape
    means = values.mean(axis=1)
    spread = np.linalg.norm(values - means[:, None], axis=(1, 2))
    row_max = np.full(queries, -np.inf)
    normalizer = np.zeros(queries)
    debt = np.zeros(queries)
    numerator = np.zeros((queries, values.shape[-1]))
    skimmed = 0
    for b in range(blocks):
        s = logits[:, b]
        new_max = np.maximum(row_max, s.max(axis=1))
        rescale = np.exp(row_max - new_max)
        row_max = new_max
        a = np.exp(s - row_max[:, None])
        m = a.sum(axis=1)
        numerator *= rescale[:, None]
        normalizer = normalizer * rescale + m
        debt *= rescale
        cost = spread[b] * np.sqrt(np.maximum(0, m * (a.max(axis=1) - m / n)))
        if np.all(debt + cost <= eps * normalizer):
            debt += cost
            numerator += m[:, None] * means[b]
            skimmed += 1
        else:
            numerator += np.einsum("qn,nd->qd", a, values[b])
    return numerator / normalizer[:, None], debt / normalizer, skimmed


def check_budget(rng, repetitions=512):
    skipped = 0
    for _ in range(repetitions):
        # Deliberately vary block mass and within-block dispersion to exercise
        # both branches. The hit rate has no interpretation for real H3 data.
        q, blocks, n, d = 4, 12, 32, 32
        s = rng.normal(size=(q, blocks, n)) + rng.normal(size=(1, blocks, 1)) * 5
        v = rng.normal(size=(blocks, n, d)) * np.exp(rng.uniform(-7, 0, (blocks, 1, 1)))
        v += rng.normal(size=(blocks, 1, d))
        eps = 0.1
        out, certificate, count = pv_budgeted(s, v, eps)
        flat = s.reshape(q, -1)
        a = np.exp(flat - flat.max(axis=1, keepdims=True))
        prob = a / a.sum(axis=1, keepdims=True)
        full = np.einsum("qi,id->qd", prob, v.reshape(-1, d))
        assert np.all(np.isfinite(full)) and np.all(np.isfinite(out))
        assert np.all(np.linalg.norm(out - full, axis=1) <= certificate + 1e-12)
        assert np.all(certificate <= eps + 1e-12)
        skipped += count
    assert 0 < skipped < blocks * repetitions
    print(f"Online PV: {q*repetitions} query errors <= certificate <= epsilon (+1e-12 tolerance)")


if __name__ == "__main__":
    generator = np.random.default_rng(20261218)
    check_cube(generator)
    check_mass(generator)
    check_pv(generator)
    check_budget(generator)

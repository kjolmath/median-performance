"""An exact float64 median, with a serial and a two-process implementation.

Run:    python median_experiment.py
Needs:  Python 3.9+ and NumPy

Both implementations sort two halves with an explicit merge sort. They then
merge only as far as the middle position. The input is read-only to both.
Any NaN propagates. Infinities are ordered normally. The mean of opposite
infinities is NaN. The returned Python float has binary64 precision.
"""

import math
import multiprocessing as mp
import os
import platform
import sys
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from time import perf_counter_ns

import numpy as np


def midpoint(lower, upper):
    """Average two Python floats, including large and subnormal values."""
    total = lower + upper
    if math.isinf(total) and math.isfinite(lower) and math.isfinite(upper):
        # Their finite sum overflowed. Both numbers are large enough to halve exactly.
        return lower / 2.0 + upper / 2.0
    return total / 2.0


def merge_sort_block(block):
    """Sort a copy of one array block using bottom-up merge sort."""
    source = block.tolist()
    length = len(source)
    target = [0.0] * length
    width = 1
    while width < length:
        # Adjacent runs of 'width' items are already individually sorted.
        for start in range(0, length, 2 * width):
            middle = min(start + width, length)
            end = min(start + 2 * width, length)
            left, right, out = start, middle, start
            while left < middle and right < end:
                if source[left] <= source[right]:
                    target[out] = source[left]
                    left += 1
                else:
                    target[out] = source[right]
                    right += 1
                out += 1

            # At most one run has values left. Its remainder is already ordered.
            if left < middle:
                target[out:end] = source[left:middle]
            else:
                target[out:end] = source[right:end]
        source, target = target, source
        width *= 2
    return source


def middle_of_two_sorted_halves(left, right):
    """Read the next smallest value until both required ranks have been seen."""
    total = len(left) + len(right)
    upper_index = total // 2
    i, j = 0, 0
    previous = current = 0.0
    for _ in range(upper_index + 1):
        previous = current
        if j == len(right) or (i < len(left) and left[i] <= right[j]):
            current = left[i]
            i += 1
        else:
            current = right[j]
            j += 1
    if total % 2 == 1:
        return current
    return midpoint(previous, current)


def _median(values, pool):
    if not isinstance(values, np.ndarray):
        raise TypeError("Expected a NumPy array.")
    if values.ndim != 1 or values.size == 0:
        raise ValueError("Expected a nonempty, one-dimensional array.")
    if values.dtype.kind != "f" or values.dtype.itemsize != 8:
        raise TypeError("Expected float64 values.")
    if values.size == 1:
        return float(values[0])
    if np.isnan(values).any():
        return math.nan

    cut = values.size // 2
    if pool is None:
        left = merge_sort_block(values[:cut])
        right = merge_sort_block(values[cut:])
    else:
        # The child sorts the left half while the calling process sorts the right.
        future_left = pool.submit(merge_sort_block, values[:cut])
        right = merge_sort_block(values[cut:])
        left = future_left.result()
    return middle_of_two_sorted_halves(left, right)


def median_serial(values):
    """Single-process CPU baseline."""
    return _median(values, None)


def worker_pool():
    """One child plus the caller gives two sorting processes."""
    return ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn"))


def median_parallel(values, pool=None):
    """Use an existing worker, or start and close a worker for one call."""
    if pool is not None:
        return _median(values, pool)
    with worker_pool() as new_pool:
        return _median(values, new_pool)


# The following helpers are for verification and timing, outside the algorithm.
def insertion_sort(items):
    """Independent, simple sort for small test inputs and lists of trial times."""
    ordered = list(items)
    for i in range(1, len(ordered)):
        value = ordered[i]
        j = i
        while j > 0 and ordered[j - 1] > value:
            ordered[j] = ordered[j - 1]
            j -= 1
        ordered[j] = value
    return ordered


def exact_reference(finite_values):
    """Small finite arrays only. Use exact rational arithmetic for the average."""
    ordered = insertion_sort(finite_values.tolist())
    upper = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return ordered[upper]
    lower_value = Fraction.from_float(ordered[upper - 1])
    upper_value = Fraction.from_float(ordered[upper])
    return float((lower_value + upper_value) / 2)


def check_result(actual, expected):
    # Exact numeric equality gives rtol = atol = 0; NaNs are matched explicitly.
    if actual != expected and not (math.isnan(actual) and math.isnan(expected)):
        raise AssertionError(f"Expected {expected!r}, got {actual!r}")


def verify(pool):
    rng = np.random.default_rng(2026)
    biggest = sys.float_info.max
    tiny = math.ulp(0.0)  # smallest positive binary64 subnormal
    cases = [
        ("given example", [8, 2, 5, 1], 3.5),
        ("odd", [9, -1, 3, 5, 0], 3.0),
        ("singleton", [-7], -7.0),
        ("two values", [-8, -2], -5.0),
        ("two separated halves", [1, 2, 3, 100, 101, 102], 51.5),
        ("unbalanced duplicates", [1, 1, 1, 1, 8, 9, 10], 1.0),
        ("all equal", [4] * 12, 4.0),
        ("reversed order", list(range(20, 0, -1)), 10.5),
        ("largest finite pair", [biggest, biggest], biggest),
        ("negative largest finite pair", [-biggest, -biggest], -biggest),
        ("cancelling extremes", [-biggest, biggest], 0.0),
        ("two subnormals", [tiny, tiny], tiny),
        ("subnormal rounding tie", [tiny, 2 * tiny], 2 * tiny),
        ("positive infinity", [1, math.inf], math.inf),
        ("negative infinity", [-math.inf, -math.inf], -math.inf),
        ("infinities around a finite value", [-math.inf, 7, math.inf], 7.0),
        ("opposite infinities", [-math.inf, math.inf], math.nan),
        ("propagate NaN", [0, 2, math.nan], math.nan),
        ("singleton NaN", [math.nan], math.nan),
        ("signed zeros", [-0.0, 0.0], 0.0),
    ]
    arrays = [(name, np.array(items, dtype=np.float64), expected)
              for name, items, expected in cases]
    view = np.arange(21, dtype=np.float64)[18:1:-3]
    view.setflags(write=False)
    arrays.append(("read-only strided view", view, 10.5))
    arrays.append(("non-native byte order", np.array([7, 1, 2, 9], dtype=">f8"), 4.5))
    # Every size 1..64, both continuous values and many ties.
    for size in range(1, 65):
        normal = rng.standard_normal(size)
        repeated = rng.integers(-3, 4, size=size).astype(np.float64)
        for sample in (normal, repeated):
            arrays.append((f"seeded n={size}", sample, exact_reference(sample)))

    for name, values, expected in arrays:
        before = values.tobytes()
        try:
            check_result(median_serial(values), expected)
            check_result(median_parallel(values, pool), expected)
        except AssertionError as error:
            raise AssertionError(f"{name}: {error}") from error
        if values.tobytes() != before:
            raise AssertionError(f"{name}: input was modified")

    invalid = [
        ([], TypeError),
        (np.array([], dtype=np.float64), ValueError),
        (np.ones((1, 2), dtype=np.float64), ValueError),
        (np.array([1, 2], dtype=np.int64), TypeError),
        (np.array([1, 2], dtype=np.float32), TypeError),
    ]
    for values, error_type in invalid:
        for function in (median_serial, lambda a: median_parallel(a, pool)):
            try:
                function(values)
            except error_type:
                continue
            raise AssertionError(f"Expected {error_type.__name__} for invalid input.")
    return len(arrays), len(invalid)


def trial_time_ms(function, values, calls):
    start = perf_counter_ns()
    for _ in range(calls):
        answer = function(values)
    elapsed = perf_counter_ns() - start
    return elapsed / (1_000_000 * calls), answer


def benchmark(pool, sizes, rounds=5):
    """Use the median per-call wall time. Each round uses identical input bytes."""
    if rounds < 1 or rounds % 2 != 1:
        raise ValueError("Use a positive odd number of rounds.")
    rng = np.random.default_rng(314159)
    modes = ("serial", "reused", "fresh")
    functions = (median_serial, lambda a: median_parallel(a, pool), median_parallel)
    rows = []
    for size in sizes:
        values = rng.standard_normal(size)
        values.setflags(write=False)
        batch = 32 if size <= 1_024 else 1
        trials = {name: [] for name in modes}
        # Start the reused worker and warm this workload outside the measured runs.
        expected = median_serial(values)
        check_result(median_parallel(values, pool), expected)
        for trial in range(rounds):
            # Rotate execution order so that serial does not always run first.
            for offset in range(len(modes)):
                index = (trial + offset) % len(modes)
                name = modes[index]
                calls = 1 if name == "fresh" else batch
                duration, answer = trial_time_ms(functions[index], values, calls)
                check_result(answer, expected)
                trials[name].append(duration)
        serial, reused, fresh = [insertion_sort(trials[name])[rounds // 2] for name in modes]
        rows.append((size, serial, reused, fresh))
        print(f"{size:>10,d} {serial:>12.5f} {reused:>12.5f} {serial/reused:>10.4f} "
              f"{fresh:>12.5f} {serial/fresh:>11.6f}", flush=True)
    return rows


def environment():
    cpu = platform.processor() or platform.machine()
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as stream:
            for line in stream:
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    return (f"{platform.system()} {platform.machine()}, {cpu}, {available} visible logical CPUs, "
            f"Python {platform.python_version()}, NumPy {np.__version__}")


def main():
    print(environment(), flush=True)
    example = np.array([8, 2, 5, 1], dtype=np.float64)
    with worker_pool() as pool:
        print(f"Example: serial={median_serial(example)}, "
              f"two processes={median_parallel(example, pool)}", flush=True)
        valid, invalid = verify(pool)
        print(f"Passed {valid} valid cases and {invalid} invalid-input cases in both versions.",
              flush=True)
        print("Median per-call wall time in milliseconds, 5 rounds. S = serial time / variant time.")
        print(f"{'n':>10} {'serial ms':>12} {'reused ms':>12} {'S reused':>10} "
              f"{'fresh ms':>12} {'S fresh':>11}", flush=True)
        benchmark(pool, (4, 257, 1_024, 4_096, 16_385, 65_536, 262_145, 1_000_000))


if __name__ == "__main__":
    mp.freeze_support()
    main()

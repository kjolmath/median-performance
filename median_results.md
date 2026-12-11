# Computing a median step by step in Python

## 1. Problem formulation

Given a nonempty, one-dimensional NumPy array of `n` float64 values, return one binary64 number. The caller's array keeps its original order. Positions in the sorted order are indexed from zero.

| Array length | Positions to read | Result |
|---|---|---|
| Odd | `n // 2` | Value at that position |
| Even | `n // 2 - 1` and `n // 2` | Sum of the two values divided by two |

Negative values, duplicates, read-only arrays and strided arrays are supported. The experiment uses an explicit convention for special values. Any input NaN produces NaN. Infinities participate in the ordering, and averaging negative infinity with positive infinity produces NaN. Positive and negative zero compare equal. An empty array, the wrong number of dimensions or a different element type raises an error.

## 2. Serial CPU baseline

The example `[8, 2, 5, 1]` illustrates all the steps.

1. Split the input into `[8, 2]` and `[5, 1]`.
2. Sort each half in sequence with a hand-written merge sort. Start with runs of length one, compare the front values of adjacent runs, and copy the smaller value to a work buffer. Double the run length on each pass. The sorted halves are `[2, 8]` and `[1, 5]`.
3. Put a cursor at the start of each sorted half. Compare the two front values, take the smaller one, and advance its cursor. The first three values taken are `1, 2, 5`.
4. Stop at index `4 // 2 = 2`. The previous value is `2` and the current value is `5`, so the median is `(2 + 5) / 2 = 3.5`. For an odd length, return the current value directly.

Each half remains ordered as its cursor advances, so the smaller front value is always the next value in global sorted order. Once the upper middle position is reached, every value needed for the median has been seen. The code implements the comparisons, merges, rank choice and averaging explicitly. NumPy supplies array storage, input checks and benchmark data.

## 3. Two-process implementation

Both versions perform the same operations. In the accelerated version, one child process sorts the left half while the calling process sorts the right half. The caller waits for the sorted left half and carries out the same final cursor scan. Two processes can execute the Python comparison loops on separate CPU cores because each has its own interpreter and global interpreter lock.

Sorting costs `O(n log n)` time, and the final scan costs `O(n)` time and `O(1)` extra space. The full algorithm uses `O(n)` auxiliary memory for the local lists, merge buffers and temporary copies. With two processes, the left half must also travel to the child and its sorted values must travel back. For scale, one million float64 input values alone occupy 8,000,000 bytes.

## 4. Correctness verification

Both implementations passed **150 valid cases and 5 invalid-input cases each**. The valid cases cover the supplied example, odd and even lengths, duplicates, reversed input, read-only strided input, non-native byte order, infinities, NaN, and floats near the largest and smallest representable magnitudes. The tests also check that the input bytes are preserved.

The 150 cases include 128 arrays generated with seed 2026, with one continuous-valued array and one duplicate-heavy array for each length from 1 through 64. An independent insertion sort finds the expected middle positions. For two finite middle values the test computes the reference average with exact rational arithmetic and rounds once to float64.

The comparison uses **absolute tolerance 0 and relative tolerance 0**, with NaNs matched explicitly. Rank selection only compares original values. The only arithmetic affecting a finite result is the final average. In the implementation, when adding two finite middle values overflows, each is halved before addition. Otherwise, adding first preserves tiny values, including a pair of equal subnormals.

## 5. Performance comparison

Measurements used Linux x86-64, an AMD EPYC 9V74, Python 3.12.16 and NumPy 2.3.5. The environment exposed nine logical CPUs. The serial version used one sorting process and the parallel version used two.

At each size all three configurations processed the same read-only float64 array of standard-normal values, generated outside the timer with seed 314159. Sizes range from four to one million values. Each table entry is the median of five per-call wall-clock measurements using `perf_counter_ns()`. The execution order rotates between rounds. For sizes up to 1,024, the serial and reused-worker measurements each average 32 calls within a round. Fresh-worker measurements always time one complete call. For larger sizes every measurement times one call.

**Reused worker** measures repeated use of an already running process pool. **Fresh worker** includes creating the pool, starting the interpreter, sorting, returning the result and shutting down the pool. Validation, work-buffer allocation, interprocess data transfer where applicable, and the final scan are inside the timer.

| Values | Serial (ms) | Reused worker (ms) | Speedup, reused | Fresh worker (ms) | Speedup, fresh |
|---:|---:|---:|---:|---:|---:|
| 4 | 0.00563 | 0.19077 | 0.0295× | 123.42931 | 0.000046× |
| 257 | 0.18528 | 0.43369 | 0.4272× | 116.82145 | 0.001586× |
| 1,024 | 0.98045 | 1.33189 | 0.7361× | 123.04777 | 0.007968× |
| 4,096 | 5.08181 | 5.66193 | 0.8975× | 117.57682 | 0.043221× |
| 16,385 | 23.36264 | 24.82221 | 0.9412× | 135.17778 | 0.172829× |
| 65,536 | 113.75925 | 77.65455 | 1.4649× | 194.46658 | 0.584981× |
| 262,145 | 536.17404 | 349.48877 | 1.5342× | 429.38251 | 1.248710× |
| 1,000,000 | 2,928.34964 | 1,598.37249 | 1.8321× | 1,664.23833 | 1.759573× |

Speedup is `S = serial time / parallel time`. The serial baseline has `S = 1` at every size when compared with itself. Values above 1 mean a speedup, 1 means equal measured times, and values below 1 mean a slowdown. For one million values and a reused worker, `2,928.34964 / 1,598.37249 ≈ 1.8321`. The corresponding time reduction is `100 × (2,928.34964 − 1,598.37249) / 2,928.34964 ≈ 45.42%`.

## 6. Interpretation

- **Small arrays.** At four values, serial execution took about 5.6 microseconds. Even with the worker available, submitting a job and receiving its result took much longer than sorting these few values locally.
- **Near parity.** At 16,385 values, reusing the worker took 24.82 ms versus 23.36 ms serially, about 6.25% longer. Here the overlap in sorting largely offset communication costs.
- **Where reuse mattered.** At 65,536 values the reused worker achieved 1.46× speedup. Creating a fresh worker for that same input gave 0.585× speedup, so a single call still took longer than the baseline.
- **Large arrays.** At one million values the result was 1.83× with reuse and 1.76× with startup included. More sorting work could overlap, while data transfer and the final scan still took time. The first measured win occurred at 65,536 values with reuse and 262,145 with a fresh worker. These are the first wins among the sampled sizes on this machine.

## Reproduce the experiment

Use Python 3.9 or later with NumPy installed. From the directory containing the Python file, run

```bash
python median_experiment.py
```

The script prints the example, verifies both implementations and measures all three configurations. To use just the serial function in another Python program

```python
import numpy as np
from median_experiment import median_serial

values = np.array([8, 2, 5, 1], dtype=np.float64)
print(median_serial(values))  # 3.5
```

Use `median_parallel(values)` for a single parallel call. For a series of calls, create a worker with `with worker_pool() as pool:` and pass `pool` to `median_parallel(values, pool)`. In a script that starts processes, put the calling code under an `if __name__ == "__main__":` guard as shown in the supplied program.

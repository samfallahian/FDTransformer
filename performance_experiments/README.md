### Cube compression benchmark

Run from the project root (requires `gzip`, `zstd`, and `lz4` on PATH):

```bash
python3 performance_experiments/benchmark_compression.py
```

Use `--input-root`, `--seed`, `--count`, and `--output` to change the input,
sample or result location. The experiment selects files uniformly without
replacement from the **currently available intermediate files**, decompresses
their gzip pickle streams, and measures compression and decompression via CLI
processes and temporary files. It checks each decompressed stream against the
original using SHA-256 and removes its temporary files. Times include process
startup and file I/O, but not hashing or initial gzip decompression; OS caching,
thread scheduling and other workloads affect timings. No pickle is executed.

### Results

On an Apple M4 Pro, Apple gzip 487.40.2, zstd 1.6.0 and lz4 1.11.1,
seed 20261210 selected `6p6/0733`, `5p2/0129`, and `7p2/0677` from
four available intermediates. Each codec was run once per file; the following
are arithmetic means. Detailed per-file timings and hashes are in
`results.json`.

| Format | Mean size (bytes) | Write (s/file) | Read (s/file) | Estimated 12,000 files (GiB) |
| --- | ---: | ---: | ---: | ---: |
| Existing gzip | 36,187,260 | — | — | 404.42 |
| gzip level 6 | 37,192,205 | 3.839 | 0.129 | 415.66 |
| gzip level 9 | 36,187,251 | 43.375 | 0.128 | 404.42 |
| zstd level 1, 4 threads | 38,199,774 | 0.122 | 0.092 | 426.92 |
| zstd level 3, 4 threads | 21,017,340 | 0.070 | 0.080 | 234.89 |
| zstd level 6, 4 threads | 14,852,758 | 0.187 | 0.078 | 165.99 |
| lz4 level 1 | 53,256,106 | 0.062 | 0.047 | 595.18 |

The estimate is `mean compressed bytes × 12,000 / 1,073,741,824`.
All 18 round trips matched exactly. The level-6 zstd projection is about
238 GiB smaller than the existing-gzip projection and below the approximately
386 GiB available when tested. It is the strongest size/speed tradeoff among
these measured settings; level 3 is faster but larger.

The sample is three of only four generated files, not a random sample of all
12,000 time steps, so capacity and speed for a full run are uncertain. The
compression benchmark excludes cube construction and serialization; CLI gzip
timings do not measure pandas' gzip writer. Threaded compression can increase
memory use when multiple pipeline workers run concurrently. The pipeline still
writes and reads gzip pickles: adopting zstd requires compatible writer and
reader changes and a suitable zstd dependency. No full dataset was generated.
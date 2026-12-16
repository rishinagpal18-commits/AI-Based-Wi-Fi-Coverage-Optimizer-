# Procedural dataset mode estimates

These time and compressed-size figures come from four timed pilot samples per mode. They include layout generation, simulator inference, and representative NPZ compression; totals are linear extrapolations, not full dataset runs.

- Environment: Python `3.13.5`, `Linux-6.18.44-x86_64-with-glibc2.41`, processor `not reported by platform module`, NumPy `2.3.5`, SciPy `1.17.0`.
- Estimates are for one worker; actual runtime depends on layout complexity, compression, process setup, storage, and hardware. `--workers N` prints an idealized N-way time only, not an observed speedup.

| Mode | Samples | Canvas | Pilot mean s/sample | Linear one-worker time | Estimated compressed tensors + representative metadata | Raw tensor bytes (X + y only) |
|---|---:|---:|---:|---:|---:|---:|
| `fast` | 2,000 | 64×64 | 0.01158 | 23.2 seconds (23.2 s) | 87,078,500 bytes | 229,376,000 bytes |
| `full` | 20,000 | 128×128 | 0.02592 | 8.6 minutes (518.4 s) | 3,248,640,000 bytes | 9,175,040,000 bytes |

## Method and cautions

wall-clock timing of procedural generation + simulator + single-sample NPZ compression, then linear extrapolation; not a full dataset run.

Compressed bytes extrapolate a four-sample average and can be materially wrong for a larger dataset; they are storage-planning estimates, not guarantees. Raw tensor byte counts exclude layout JSON, shard metadata, manifest/stats files, and OOD samples. OOD hand-made preset samples are generated separately from the requested number of synthetic layouts.

The full `--full` dataset was not generated for this estimate. Run `python ml/make_dataset.py --full --estimate-only --seed 20261010` on the target workstation for a local pilot. The final actual run writes its own `dataset_stats.json` and `dataset_stats.md`.

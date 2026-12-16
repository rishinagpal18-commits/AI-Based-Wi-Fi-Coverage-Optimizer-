# Procedural RSSI dataset

`layout_generator.py` creates seeded, schema-valid single-router floor plans. `make_dataset.py` simulates each router independently using `core.propagation.predict_rssi_grid`; it does not combine routers or train a model. Multi-router network assignment and combination remain the job of Step 4 (`core/network.py`).

## Modes and commands

From the repository root on Windows:

```bat
REM Small benchmark / sizing estimate (does not create the dataset)
python ml\make_dataset.py --fast --estimate-only --seed 20261010 --workers 1
python ml\make_dataset.py --full --estimate-only --seed 20261010 --workers 1

REM The fast release dataset: 2,000 synthetic layouts at 64 x 64
python ml\make_dataset.py --fast --seed 20261010 --workers 4

REM The full release dataset: 20,000 synthetic layouts at 128 x 128
python ml\make_dataset.py --full --seed 20261010 --workers 4
```

The default output folders are `datasets/wifi_twin_fast/` and `datasets/wifi_twin_full/`. Use `--output <path>` to choose a different destination. Existing non-empty output directories are protected; `--overwrite` is required to replace one. The default shard size is 32 samples. `--workers` uses the explicit multiprocessing `spawn` context, module-level worker functions, and the standard `if __name__ == "__main__"` / `freeze_support()` guard for Windows compatibility. Use `--workers 1` for debugging or `--workers 4` as a starting point, then benchmark on the target machine.

For a quick end-to-end smoke test, use a disposable folder:

```bat
python ml\make_dataset.py --samples 12 --size 32 --seed 20261010 --workers 1 --shard-size 4 --output datasets\smoke
```

`--samples` and `--size` override the canonical mode defaults for tests; at least three generated layouts are needed for three non-empty generated splits. `--no-ood` skips the hand-made out-of-distribution set, but release datasets should keep OOD enabled.

## Procedural sampling

- Outer dimensions are sampled from 8–20 m by 7–18 m, with 0.30 m exterior canvas margin. Each layout has a recursively subdivided room graph and exactly one randomly placed router.
- External wall thickness is sampled from 0.18–0.30 m. Ordinary internal walls use 0.07–0.15 m, with a 12% heavy-interior-wall branch using 0.15–0.22 m.
- External materials are weighted toward brick and RCC; internal materials are weighted toward drywall, brick, wood, with a small RCC branch. Doorways are modelled as true openings; some internal door openings are closed wood/metal doors. Exterior walls may include glass windows.
- Each internal partition independently has a 10% probability of being skewed at one endpoint by up to 0.35 m to create diagonal/irregular geometry. Small finite datasets can differ from 10%; the actual rate is recorded in the statistics report.
- TX power is sampled from 14–22 dBm, antenna gain from 1–4 dBi, and band from 2.4/5 GHz. Channels are chosen from common 2.4 GHz channels (1/6/11) or valid 5 GHz channels.
- Each generated layout has a single router and therefore contributes exactly one generated training sample. The per-sample `layout_id` is the split grouping key. The seeded group splitter assigns 80/10/10 train/validation/test; it never splits pixels or samples from the same layout across partitions.

These layouts are procedural simulations, not validated architectural drawings. They use axis-aligned recursive room subdivision plus occasional skewed partitions, one planar floor, and a simple doorway/window model. Real homes have more varied geometry, materials, clutter, wall construction, and router placement.

## Tensor format

Each compressed NPZ shard is safely loadable using `numpy.load(path, allow_pickle=False)` and contains:

- `X`: float32 array shaped `[N, 6, H, W]`.
- `y`: float32 simulator RSSI labels shaped `[N, H, W]`, in dBm.
- Metadata vectors including `layout_id`, `router_id`, `layout_json`, seed, band, TX power, router position, cell size, wall/room counts, and split.

`X` channel order is fixed in `manifest.json` and `dataset_stats.json`:

1. `wall_loss_db`: simulator direct-ray wall-loss diagnostic in dB, per target cell.
2. `router_position`: one-hot indicator at the grid cell nearest the router coordinate. Exact router coordinates are also stored in metadata.
3. `distance_to_router_m`: Euclidean distance in metres.
4. `band_ghz`: a constant plane containing 2.4 or 5.0.
5. `tx_power_dbm`: a constant plane containing TX power in dBm.
6. `cell_size_m`: a constant plane containing physical metres per pixel, so fixed-size tensors retain physical scale information.

The floor plan is centered and fit to a square physical canvas. `cell_size_m = (max(layout width, layout height) + 0.6 m) / H`; therefore fast mode is 64×64 and full mode is 128×128, with a variable cell-size input channel. This is a resize-by-cell-scale operation rather than deforming the floor-plan geometry. `y` comes from the physics simulator using deterministic defaults and shadow fading disabled.

## Out-of-distribution (OOD) evaluation

Every run with OOD enabled creates `ood/<preset>.npz` files from the six hand-made layouts under `examples/presets/`. Each router in a preset becomes a distinct sample, predicted independently with that router alone. Routers are not combined into a multi-router RSSI target. All samples from a given handmade layout live only in `ood/`; none enter the generated train/validation/test splits. Keep this set separate when training and evaluating a learned model.

## Dataset stats and time estimates

Each completed generation writes:

- `manifest.json`: dataset mode, seed, feature channels, split counts, and shard list.
- `dataset_stats.json`: machine-readable observed counts, sampling distributions, wall/room statistics, per-image RSSI summaries, elapsed time, compressed bytes, and the split-leakage check.
- `dataset_stats.md`: a human-readable version of the same observations.

Statistics are calculated from the actual samples written by the run. The per-image RSSI quantiles in the report are distributions across sample-level summaries, not pooled pixel-level quantiles. Dataset labels are synthetic propagation outputs, not measured RF values.

`--estimate-only` measures a four-sample pilot at the selected mode's full tensor resolution (including generation, propagation, and representative NPZ compression) and linearly extrapolates total time and tensor storage. It prints an idealized time divided by `--workers` for context, not a promise: process start-up, serialization, storage, workload variability, and CPU scaling affect real wall time. For reliable planning, benchmark on the actual development machine and use the generated dataset report's measured elapsed time.

The estimates recorded in `benchmarks/dataset_estimates.json` were obtained by running these pilots in the current Linux sandbox; they are not Windows measurements or guaranteed duration. Storage estimates use the small pilot's compressed sample size, so actual shard metadata/layout JSON and compression differences can increase output size. Raw float32 tensors alone take about 229 MB for fast mode and 9.18 GB for full mode before metadata and compression.

## Reproducibility and limits

- `--seed` is the base seed. Each layout seed is derived from `SeedSequence([base_seed, sample_index])`, so sample geometry does not depend on the worker scheduling order or worker count.
- Use the same mode, seed, generator version, and core propagation settings to reproduce outputs.
- There is no learned model, no measured-site target, and no random shadow fading in these targets. The dataset learns this version of the simulator, including its simplifications; it is a training scaffold, not a substitute for field calibration.


## Step 6 additions to new shards

Newly generated shards include `antenna_gain_dbi` metadata and a `mask` plane that marks cell centres inside the rectangular outer wall envelope. The mask excludes padded corners from the model loss and metrics; walls and room cells remain valid targets. The six model input channels and the `y` RSSI target are unchanged. Older Step 5 shards are still accepted: training reconstructs their envelope mask and obtains antenna gain from the embedded layout JSON when possible.

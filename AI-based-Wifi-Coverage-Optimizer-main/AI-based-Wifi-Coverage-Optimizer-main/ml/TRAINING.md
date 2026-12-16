# wifi_twin learned propagation model (Step 6)

## What the model predicts

`ml.model.ExcessLossUNet` is a compact, three-level encoder/decoder U-Net. It consumes six raw raster channels in the exact order used by the generated NPZ datasets:

1. direct-ray wall-loss diagnostic (dB)
2. router position indicator
3. distance to router (m)
4. band (GHz; 2.4 or 5.0)
5. TX power (dBm)
6. grid cell size (m)

Its output is **non-negative excess path loss (dB)**, not RSSI. The reference physics engine's free-space RSSI is

`free_space_rssi_dbm = tx_power_dbm + antenna_gain_dbi - FSPL(distance_m, band_ghz)`

and the training target is

`excess_loss_db = max(free_space_rssi_dbm - simulator_rssi_dbm, 0)`.

The predicted RSSI is reconstructed as `free_space_rssi_dbm - predicted_excess_loss_db`. This makes distance decay a known physical term rather than asking the network to relearn it. The U-Net normalizes feature planes internally, so ONNX consumes the raw channels. The first six channels are preserved; antenna gain is a per-sample metadata value because it cancels out of the excess-loss target.

The floor-plan mask includes cell centres inside the rectangular outer wall envelope and excludes the square canvas padding. It does not try to remove rooms blocked by walls; those floor cells are relevant radio prediction targets. New Step 6 shards write `mask` and `antenna_gain_dbi`. Old Step 5 shards remain readable: the mask is reconstructed from layout bounds and antenna gain is read from embedded layout JSON when available.

## Training commands

First create the dataset. Run the quick path on a Windows CPU:

```bat
python ml\make_dataset.py --fast --seed 20261010 --workers 2
python -m pip install -r requirements-ml.txt
python -m ml.train --fast --device cpu --seed 20261010
```

`--fast` uses 2,000 samples at 64×64, a compact base width of 8, 16 samples per batch, up to 25 epochs, and patience 6. This is configured toward the 30-minute hackathon target, but actual wall time varies by CPU, storage, and library build and has not been benchmarked in this deliverable.

For a free Colab/Kaggle GPU runtime, generate the 20k / 128×128 dataset and train on CUDA:

```bash
python ml/make_dataset.py --full --seed 20261010 --workers 2
python -m pip install -r requirements-ml.txt
python -m ml.train --full --device cuda --seed 20261010
```

`--full` defaults to 60 epochs, batch size 32, with early stopping. The dataset can occupy several GB; check runtime storage before generation. Use `--loader-workers 0` first on Windows for the simplest diagnostics, then raise it if data loading is a bottleneck.

Both modes save `models/<mode>/best.pt`, `last.pt`, `training_report.json`, and `training_report.md`. Checkpoints include state dict, epoch, random seed, history, model configuration, channel order, target definition, and resolution. Train/validation/test grouping is by layout ID, not by pixel. The six hand-made presets are loaded only through the separate OOD split during evaluation, never used for training or the validation-based early stopping criterion.

## Physics-respecting augmentation

Each training sample may be reflected horizontally/vertically and rotated by a multiple of 90 degrees. Every spatial feature plane, target and mask undergo the same transformation. There is no arbitrary-angle interpolation, no independent channel shuffling, and no scaling that would alter metres-per-cell. The scalar band, TX and cell-size planes transform spatially along with the image but retain their values.

## Loss, seed, and early stopping

The loss is masked mean-squared error over valid envelope cells. Non-finite loss stops training; gradient norm is clipped at 5. AdamW and ReduceLROnPlateau are used. The checkpoint with the lowest validation excess-loss RMSE is saved as `best.pt`; training stops after `--patience` epochs without improvement. Python, NumPy and PyTorch seeds are set to the CLI seed. Exact bitwise reproducibility is not guaranteed across CPU/GPU hardware or library versions.

## Evaluation and baselines

```bat
python -m ml.evaluate --fast --checkpoint models\fast\best.pt --data-dir datasets\wifi_twin_fast --device cpu
```

For full/OOD evaluation, use `--full`, the corresponding `models\full\best.pt`, and `datasets\wifi_twin_full`.

The evaluator reports these metrics separately for the held-out generated-layout test split and hand-made preset OOD split:

- RSSI RMSE, MAE, and 90th percentile absolute error, all in dB.
- Dead-zone classification F1 using a fixed -85 dBm threshold (same boundary as the existing `core.network` dead class).
- Baselines: free-space only (zero extra loss); a train-fitted linear log-distance residual; and exact ray-wall-piece crossing count multiplied by a fixed, assumed 5 dB per crossing.
- Median/mean U-Net forward time versus the full physics simulator-call time. Model timing excludes input construction, disk I/O and Python preprocessing; the two timing scopes are described in the JSON output.

P90 is maintained with a 0.01 dB histogram to keep full split memory bounded. It is therefore quantized to that bin width. All labels are generated by `core.propagation`; excellent test scores only indicate agreement with the simulator's own assumptions, not verified radio accuracy.

## ONNX export and smoke check

```bat
python -m ml.export_onnx --checkpoint models\fast\best.pt --output models\fast\wifi_twin_fast.onnx
python -m ml.export_onnx --checkpoint models\full\best.pt --output models\full\wifi_twin_full.onnx
```

Export uses ONNX opset 17, a fixed spatial canvas from the checkpoint and dynamic batch dimension. The exporter checks the model with `onnx.checker`, compares outputs from PyTorch and ONNX Runtime, and writes a JSON sidecar. The default tolerance is `rtol=1e-4`, `atol=1e-4`; export fails if the comparison misses tolerance.

Before a long training job, run this mini pipeline on your own computer:

```bat
python -m pip install -r requirements-ml.txt
python -m ml.train --smoke-test
```

The smoke test performs one forward/backward optimizer update, writes and reloads a temporary checkpoint, exports a tiny U-Net to ONNX, runs `onnx.checker`, and compares ONNX Runtime output against PyTorch. It writes `ml_smoke_report.json` in the project root. **Paste back the complete console output and the contents of `ml_smoke_report.json`.** If it fails, also paste the full traceback; do not omit the Python, PyTorch, ONNX and ONNX Runtime versions or error text.

## Runtime fallback

`ml.inference.predict_rssi(...)` looks for `models/wifi_twin_unet.onnx`, then the fast/full model paths. If the model is absent, ONNX Runtime is missing, the model cannot load, or the requested canvas shape is incompatible, the default behaviour is to call `core.propagation.predict_rssi_grid` and return an `InferenceResult` tagged `method="physics_fallback"` with a reason. Set `allow_physics_fallback=False` to make such conditions raise an error instead. A fast model is fixed to 64×64 and a full model to 128×128 because spatial model shapes are exported statically.

## Simplifications and cautions

- The learned model imitates the current synthetic simulator, including its assumed wall material loss and doorway virtual-source heuristic.
- It is a single-router predictor. Multi-router SINR/interference calculations remain in Step 4 and must be performed after each router's RSSI map is produced.
- Wall-loss input is a direct-ray diagnostic; doorway-routed propagation can differ from the direct path. Learning can only approximate the simulator's best-path result from these channels.
- Extra loss is clipped at zero to preserve a non-negative physical interpretation. If simulator changes generate a negative residual, that difference is censored by the training target and should be revisited.
- No empirical site calibration, uncertainty estimate, 3D geometry, furniture inventory, or measured-radio validation is included.

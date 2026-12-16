# Step 11 — survey calibration

## Collecting data on Windows

Run `python tools/survey_windows.py --x 2.0 --y 3.5 --output survey.csv --layout-id my-house` at each measured location, changing coordinates for each spot. Coordinates are metres in the editor's floor-plan coordinate system. Connect to the same Wi-Fi network and keep band/AP/traffic conditions as stable as practical. The script reads `netsh wlan show interfaces` and logs signal percentage plus an approximate dBm conversion (`percent / 2 - 100`). This conversion is a rough vendor/driver-dependent rule of thumb, **not calibrated RSSI**; Windows generally reports a signal quality percentage and does not expose a trustworthy calibrated RSSI through this command. Do not treat these readings as lab-grade data. The command prompts for x/y through arguments because netsh has no knowledge of map clicks; the editor Survey panel provides click-to-coordinate recording for manual RSSI readings.

Phone CSV needs columns `x,y,rssi_dbm`; optional columns are `band_ghz,tx_power_dbm,distance_m,wall_loss_db,layout_id,source`. Import/normalise with `python tools/import_survey_csv.py survey.csv --output measurements.json`. A reusable template is available at `data/measurement_template.csv`, and the evaluation helper is `python tools/evaluate_real_measurements.py data/measurement_template.csv --layout examples/presets/2bhk.json --output reports/measurement_eval.json`.

## Calibration model

`POST /api/calibrate` accepts `{layout, measurements, save}`. Bounded robust least squares fits path-loss exponent [1.2, 5], material-loss scale [0, 4], and TX offset [-20, 20] dB. It reports in-sample global-model RMSE before/after and global-model leave-one-out RMSE. Leave-one-out is reported as unavailable for fewer than five measurements. The leave-one-out score does **not** validate the residual-kriging stage as a whole; use an independent held-out survey set to evaluate the complete calibrated pipeline. With `save: true` and a saved `layout_id`, fit parameters and residual model are stored in the layout's `metadata.calibration`.

A Gaussian RBF kriging residual model provides a smooth local correction and a variance-like uncertainty estimate. It is saved in layout metadata. Measurements are capped at 300 points for this lightweight model. For the physics engine, saved global parameters are applied in the propagation formula and the residual correction is applied to the predicted RSSI maps. AI/ONNX inference and the optimizer's candidate-scoring path do not apply this calibration; validate those paths separately. The uncertainty output is heuristic and is not a statistically calibrated probability.

The Survey panel supports manual point recording, CSV import, fitting, RMSE display and a heuristic “measure here next” suggestion that prefers areas far from existing samples and routers. The suggestion is not a formal expected-information-gain optimizer.

## Limitations

Phone readings vary with chipset, antenna orientation, device placement, roaming, band steering, channel width, transmit power, human body blockage, multipath, and traffic. Windows' percentage-to-dBm approximation can introduce large errors. Global parameters may be unidentifiable if distance and wall crossings do not vary independently. Leave-one-out results on a tiny dataset are noisy. Use repeated samples and a held-out set, and never present this calibration as a guarantee of real-world throughput.

# WiFi Twin — Corrected Code Notes

This folder contains a patched copy of the submitted project.

## Changes included

- **Cache consistency:** saved-layout mutations increment a revision; prediction cache keys include the revision. Added a thread/event-based regression test for an old in-flight prediction finishing after a layout update.
- **Calibration integration:** the physics propagation API now accepts the fitted path-loss exponent, material-loss scale, and transmit-power offset. The service validates and applies saved parameters before running physics predictions.
- **Calibration geometry:** manual map measurements identify a router; the backend derives distance, radio values, and direct-path wall attenuation from the selected router and floor plan. The attenuation helper uses the same direct-path material/grazing model as the propagation engine.
- **Calibration metrics:** leave-one-out scoring is not reported for fewer than five samples; folds no longer initialize from the full-data fit. The UI safely displays unavailable metrics and clarifies that the leave-one-out score applies to the global fit only.
- **Input validation:** router transmit power and antenna gain now have explicit simulator-domain bounds in Python validation and the JSON schema.
- **Documentation:** fixed the API endpoint examples and updated calibration documentation to describe the actual behavior and remaining limits.
- **Regression tests:** added coverage for concurrency, calibrated TX-offset and wall-loss behavior, invalid parameter ranges, and manual survey geometry normalization.

## Verification performed

From the project root:

```text
python -m unittest discover -v
Ran 110 tests — OK

python -m compileall -q core ml api services tools optimizer tests
Passed

node --check web/js/app.js
Passed

python tools/validate_layouts.py
11 layouts checked — 0 failures

python -m json.tool layout.schema.json
Passed
```

## Remaining limitations

- The saved global calibration and residual correction are applied to the **physics prediction path**. The ONNX/AI inference path and the optimizer's internal candidate scoring are not calibrated by these parameters.
- The leave-one-out RMSE measures the global calibration fit, not the full residual-corrected deployed pipeline. Evaluate the latter on an independent held-out survey set before claiming real-world accuracy.
- Survey wall attenuation follows the direct path; it does not fully model the doorway-routed path selection used in grid predictions.
- The radio power and gain bounds are simulator input bounds, not universal regulatory limits.

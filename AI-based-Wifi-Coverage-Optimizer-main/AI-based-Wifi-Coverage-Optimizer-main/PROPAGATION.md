# Indoor propagation model (Step 3)

`core/propagation.py` predicts a per-router RSSI grid in dBm and a multi-router strongest-signal map. It is a deterministic, geometry-aware baseline; the material data are still editable assumption-tagged starting values, not calibrated measurements.

## Model equations

For distance `d` metres and carrier `f` GHz, the base free-space loss is

`FSPL(d, f) = 32.44 + 20 log10(max(d, d_min)) + 20 log10(f)` dB,

with a near-field distance floor of `d_min = 0.10 m` to avoid the singularity at the transmitter cell. For optional log-distance clutter exponent `n`, loss adds

`10 (n - 2) log10(max(d, 1 m))` dB.

This keeps `n = 2` identical to free-space loss; `n > 2` adds distance-dependent indoor clutter. `clutter_exponent` defaults to `2.0` (disabled correction).

For every ray crossing a split wall piece, the model adds

`crossing_loss_db + material_loss_db_per_cm * thickness_m * 100 / sin(theta)`

where `theta` is the angle between the ray and the wall plane. Perpendicular incidence has `sin(theta) = 1`. The reciprocal sine is capped by `max_grazing_factor` (default `5.0`) so nearly parallel rays cannot create unbounded attenuation. `crossing_loss_db` is an explicit configurable generic term, default `0.0 dB`; this leaves material loss as the source of attenuation until a project-specific generic crossing penalty is calibrated. Window and closed-door slabs use their pieces' material and thickness. Doorways have no wall piece and hence no direct-path wall loss.

A candidate RSSI is transmit power + antenna gain − path loss − wall losses. All loss calculations are done on NumPy vectors of target points; Python iteration is over physical wall pieces and doorway portals, not individual grid cells.

## First-order doorway virtual sources

Each doorway opening contributes one virtual source at its midpoint. A candidate portal route follows `router -> doorway midpoint -> target`; its distance is the sum of both legs, each leg pays wall-crossing losses, and a configurable doorway turning/diffraction penalty is subtracted. The model keeps the strongest RSSI across the direct ray and all portal routes. The initial `doorway_diffraction_loss_db = 6.0 dB` is a tunable heuristic, **not a sourced or measured diffraction coefficient**. A single midpoint per opening limits computation but cannot model all edge-diffraction modes or aperture-field behaviour.

## Optional shadow fading

`shadow_sigma_db=0` disables fading. A positive sigma enables a seeded normal random field smoothed by `scipy.ndimage.gaussian_filter`; correlation length in metres is converted to cells using `shadow_correlation_m / cell_size_m`. The field is re-normalized to the requested sample standard deviation for repeatability on finite grids. The default seed is `0`, so enabled fading is repeatable. The same seed and same grid create the same spatial field across routers; this is an environmental simplification, not a claim of site-calibrated covariance.

## Output and multi-router behavior

`predict_rssi_grid(layout, router=...)` returns `PropagationResult`, including best-path `rssi_dbm`, direct-only and best-doorway RSSI layers, direct-path wall loss, direct distance, axes, and grid metadata. `predict_multi_router(layout)` returns every router map plus `strongest_rssi_dbm` and the index/id of the strongest router at every cell. It takes the maximum dBm, **not a sum of powers**, and does not calculate co-channel interference or throughput.

## Simplifications and limitations

- Walls are infinitely tall, stationary 2-D centreline barriers with finite thickness used in the attenuation path factor; ceiling height, floor penetration, vertical polarization, antenna patterns, furniture shape, people, doors' actual positions, and 3-D multipath are absent.
- Segment intersections are geometric line-centre crossings. Incidence angle adjusts attenuation by the projected material thickness; finite wall-strip edge diffraction and multiple transmissions/reflections are not solved.
- Shared wall-segment endpoints are excluded from crossing tests to avoid double-charging exact corners. Rays tangent to a wall centreline are treated as no crossing; near-tangent material length is capped.
- Door openings are treated as portal points at their midpoints. The model uses one extra path per opening and a heuristic penalty, rather than a full UTD/Fresnel diffraction solver.
- The default per-crossing surcharge is zero because no generally valid sourced constant has been set. Supply `crossing_loss_db` after calibration if a lumped crossing term is wanted.
- Material coefficients in `materials.json` remain explicit assumptions. Actual losses depend on thickness, moisture, reinforcement, composition, construction and installation.
- Shadow fading is an optional correlated stochastic correction, not a trained model. Its sigma/correlation length must be calibrated against field measurements for production predictions.
- The multi-router output selects the strongest individual router. It does not account for co-channel interference, channel separation, client hardware, PHY rate, congestion or speed estimation.
- This is not a ray tracer for reflections and is not intended to replace an RF survey. Treat heatmaps as planning estimates until calibrated with measurements.

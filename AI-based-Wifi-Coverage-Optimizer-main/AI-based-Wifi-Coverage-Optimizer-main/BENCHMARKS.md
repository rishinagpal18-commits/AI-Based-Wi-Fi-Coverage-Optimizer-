# Propagation benchmark results

These timings were measured by `tools/benchmark_propagation.py` in the environment recorded below. They are observations from this run, not performance guarantees.

- Python: `3.13.5`
- Platform: `Linux-6.18.44-x86_64-with-glibc2.41`
- CPU: `AMD EPYC 9V74 80-Core Processor`
- NumPy / SciPy: `2.3.5` / `1.17.0`
- Grid cell size: `0.25 m`
- Repeats per router after warm-up: `7`
- Timing scope: predict_rssi_grid full-call elapsed time, including grid creation and material JSON load.

| Preset | Routers | Grid rows × cols | Median seconds/router | Min–max router median (s) |
|---|---:|---:|---:|---:|
| `1bhk` | 1 | 30×38 | 0.004409 | 0.004409–0.004409 |
| ↳ `router-main` | — | 30×38 | 0.004409 | 0.004377–0.004458 observed |
| `office_floor` | 3 | 50×74, 50×74, 50×74 | 0.006675 | 0.006592–0.006812 |
| ↳ `ap-west` | — | 50×74 | 0.006812 | 0.006665–0.007084 observed |
| ↳ `ap-centre` | — | 50×74 | 0.006592 | 0.006542–0.006968 observed |
| ↳ `ap-east` | — | 50×74 | 0.006675 | 0.006598–0.006992 observed |
| `hostel_corridor` | 2 | 34×82, 34×82 | 0.014589 | 0.014453–0.014724 |
| ↳ `ap-west` | — | 34×82 | 0.014453 | 0.014066–0.014579 observed |
| ↳ `ap-east` | — | 34×82 | 0.014724 | 0.014183–0.014968 observed |

## Interpretation

The figures are single-environment microbenchmarks. They include the model call's grid construction and material-library read. They do not measure HTTP overhead, browser rendering, interference/speed prediction, a learned model, or Windows-native execution. CPU load, Python/SciPy builds, and filesystem cache may change the result.

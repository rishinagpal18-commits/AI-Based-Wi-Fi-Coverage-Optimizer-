# Step 12 validation record

**Execution date:** 2026-10-10. This file records commands actually run in the build sandbox. Results are not forecasts for a Windows laptop or a real RF environment.

## Checks that passed

| Check | Actual result |
|---|---|
| `python -m unittest discover -q` | **101 tests passed** |
| `python -m compileall -q core ml api services tools optimizer tests` | Passed |
| `node --check web/js/app.js` | Passed |
| `python tools/validate_layouts.py` | **11 layouts valid, 0 failures** |
| Playwright editor smoke test | Passed; edit, drag, undo/redo, preset and JSON export flows; no browser errors |
| Playwright heatmap integration | Passed; live HTTP prediction, all heatmap modes, router/wall drag, A/B compare, PNG export and stale-request abort; no browser errors |
| Playwright optimizer smoke test | Passed; 73 candidate evaluations, 0.531 s server elapsed for the 0.5 s search budget, 0.614 s browser elapsed; no browser errors |
| Playwright PDF report download | Passed; browser downloaded the generated PDF; no browser errors |
| PDF preflight/render | Passed; generated and rendered a 4-page PDF; expected sections and key report text verified |

The browser checks ran in Chromium. The sandbox blocks direct navigation to local HTML files, so editor assets were injected into the Playwright page for the editor/heatmap/optimizer checks; these flows still issued requests to the actual localhost API server. The PDF download check called the real report endpoint and verified the downloaded file signature and size.

## Benchmark

The measured physics-engine benchmark is in [`benchmarks/step12_benchmark.json`](benchmarks/step12_benchmark.json), with its summary in [`benchmarks/STEP12_BENCHMARK.md`](benchmarks/STEP12_BENCHMARK.md). The run used six bundled example floor plans, a 0.5 m grid and three uncached measurements per layout on Python 3.13.5 / Linux x86_64. These are local simulator execution timings, not measurements of Wi-Fi signal or real-world accuracy. Three samples per layout are a small timing sample; repeat the benchmark on the demo computer before quoting machine-specific performance.

## Not verified in this sandbox

- **Ruff and mypy were not run locally** because neither executable was installed and package installation failed while the package index was unreachable. `.github/workflows/ci.yml` installs and runs both in GitHub Actions, but a green remote workflow must be observed before describing those results as passed.
- Windows `setup.bat` / `run.bat` cannot be executed in this Linux environment; verify them on a Windows 10/11 machine.
- There was no trained ONNX or PyTorch model artifact in the Step 11 source snapshot. No substitute or random-weight model is represented as pre-trained. The application uses the offline physics engine and exercises the physics fallback when AI inference cannot load a compatible model/runtime.
- All RF maps, throughput, SINR and coverage metrics are modelled estimates; no real site-survey readings were used in the example PDF or benchmark.

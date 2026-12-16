# ML tools

Step 5 adds seeded procedural floor-plan generation and sharded single-router datasets. Step 6 adds a compact PyTorch U-Net that predicts excess path loss relative to free space, masked training, held-out/OOD evaluation, physics baselines, ONNX export with parity verification, and runtime physics fallback.

Read [`DATASET.md`](DATASET.md) for generation and split details and [`TRAINING.md`](TRAINING.md) for train/evaluate/export commands, model equations, metrics, limits and the `--smoke-test` process. PyTorch/ONNX dependencies are optional and isolated in the root `requirements-ml.txt`; `requirements.txt` remains NumPy/SciPy-only for the core engine.

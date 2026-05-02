# Lip reading (LipNet-style) — local setup

## Prerequisites

- macOS Apple Silicon (or Intel with adjusted TensorFlow install)
- Python 3.10+ (this repo uses **Python 3.11** via Homebrew: `/opt/homebrew/bin/python3.11`)

## One-time setup

```bash
cd "/path/to/CLG project"
/opt/homebrew/bin/python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python -m ipykernel install --user --name=lipread --display-name="Python (LipRead)"
```

Unzip the dataset (if `data/s1` is missing):

```bash
unzip -o data.zip -d .
mkdir -p models
```

## Jupyter / Cursor

1. Select the kernel **Python (LipRead)** (or the interpreter `.venv/bin/python`).
2. Run `Untitled0.ipynb` from the top. The first code cell only documents dependencies — packages should already be installed from `requirements.txt`.

## Apple Metal (GPU) note

On **macOS**, the first imports cell **disables the Metal GPU** and sets `TF_XLA_FLAGS` so training uses **CPU** by default. That avoids errors like `NOT_FOUND: could not find registered platform` / `xla_ops.cc` during `model.fit`.

To **try Metal again** (faster but may crash), edit that cell and remove or comment out the `darwin` block that calls `tf.config.set_visible_devices([], "GPU")`, then **restart the kernel** and run from the top.

## Automated smoke test (no Jupyter)

```bash
source .venv/bin/activate
python verify_run.py
```

This runs the same data loading, model, one training step, and CTC decode on **CPU** to validate the environment.

## Training duration

The training cell uses `steps_per_epoch=10` and `epochs=1` for a quick end-to-end run. For fuller training, remove `steps_per_epoch` and increase `epochs` (e.g. 3) in that cell.

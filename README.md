# Bussgang–Kalman IoTJ experiments (reproduction code)

This repository provides **PyTorch code** to **reproduce and verify** the **simulation experiments** from the paper *Energy-Efficient State Estimation with 1-Bit Sensing: A Bussgang-Kalman Framework for Internet of Things*.

- **Paper (PDF):** [arXiv:2507.17284v2](https://arxiv.org/pdf/2507.17284v2)
- **Abstract page:** [arXiv:2507.17284](https://arxiv.org/abs/2507.17284)


## Project Layout

```text
IoTJ_github/
├── src/                   # core modules
├── scripts/               # CLI entry points
├── docs/                  # experiment catalog
├── data/generated/        # generated datasets (ignored by git)
└── artifacts/             # checkpoints (ignored by git), CSV results, figures
```

## Setup

```bash
cd IoTJ_github
python -m pip install -r requirements.txt
```

Optional editable install (uses `pyproject.toml`):

```bash
python -m pip install -e .
```

## List Available Experiments

```bash
python scripts/run_experiment.py --list
```

## Generate Datasets Only

Generate the Lorenz/NCLT data needed by a scenario without training or evaluation:

```bash
python scripts/generate_data.py --scenario reduced_bkf_identical
```

Or equivalently:

```bash
python scripts/run_experiment.py --scenario reduced_bkf_identical --generate-only
```

## Run a Scenario

Train and evaluate one scenario:

```bash
python scripts/run_experiment.py --scenario reduced_bkf_identical --train --evaluate
```

Evaluate with existing checkpoints only:

```bash
python scripts/run_experiment.py --scenario bkn_identical --evaluate
```

Run everything:

```bash
python scripts/run_experiment.py --all-scenarios --train --evaluate
```

## Plot Saved Results

```bash
python scripts/plot_results.py --scenario reduced_bkf_identical
```

Or regenerate every available figure:

```bash
python scripts/plot_results.py --all-scenarios
```

## Lorenz Paper Path Panels (single-ADC)

After you have `artifacts/results/lorenz_overview.csv` (from running the `lorenz_overview` scenario), export the paper-style trajectory panels (ground truth, noisy measurement, EKF, KalmanNet, BKF, BNet):

```bash
python scripts/plot_lorenz_paths.py
```

Defaults read that CSV and write to `artifacts/figures/lorenz_paths_single_adc/` plus `artifacts/figures/lorenz_paths_single_adc.png`. Override paths or device if needed:

```bash
python scripts/plot_lorenz_paths.py --csv-path artifacts/results/lorenz_overview.csv --device cuda
```

## Plot From `model_saved`

If you already have notebook-era checkpoints in `model_saved/`, evaluate them directly and regenerate the corresponding plot:

```bash
python scripts/plot_saved_models.py --scenario bkn_identical
```

If some files are intentionally missing, you can still plot the available models:

```bash
python scripts/plot_saved_models.py --scenario lorenz_overview --skip-missing
```

## Registered Scenarios

- `lorenz_overview`: single-ADC Lorenz benchmark with EKF/KNet/BKF/BNet and split variants
- `bkn_identical`: identical-noise BKNet sweep over inverse measurement noise and ADC count
- `bkn_heterogeneous`: heterogeneous-noise BKNet benchmark at 10 dB
- `reduced_bkf_identical`: identical-noise BKF vs reduced-BKF sweep
- `reduced_bkf_heterogeneous`: heterogeneous-noise BKF vs reduced-BKF benchmark at 10 dB
- `model_mismatch`: Lorenz model mismatch study
- `nclt_realworld`: real-world NCLT benchmark

More detail is summarized in `docs/experiment_catalog.md`.

## Notes

- Raw NCLT files are not bundled here. By default the runner expects them at `../NCLT`. Override that path with `--nclt-root` if needed.
- **Device / reproducibility:** MSE values can differ slightly between CPU and GPU. For numbers aligned with CUDA evaluation, pass `--device cuda` to `scripts/run_experiment.py` and `scripts/plot_saved_models.py` when a GPU is available. `plot_lorenz_paths.py` defaults to CUDA for checkpoint re-evaluation.
- Generated datasets are written to `data/generated`.
- Legacy notebook checkpoints can be placed under `model_saved`.
- Trainable filters are stored as `state_dict` checkpoints under `artifacts/checkpoints`.
- Evaluation summaries are saved as CSV files under `artifacts/results`.
- Figure scripts read those CSV files and write plots to `artifacts/figures`.

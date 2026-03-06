# NutriVision Research Workflow

This folder contains reproducible scripts for dataset preparation, training, benchmarking, and model selection.

## 1) Prepare dataset manifests (70/15/15)

```bash
python3 backend/research/scripts/prepare_food101_subset.py \
  --dataset-root /path/to/food-101 \
  --mapping-json backend/research/class_mapping_food101.json \
  --output-dir backend/research/manifests \
  --seed 42
```

Outputs:
- `backend/research/manifests/train.csv`
- `backend/research/manifests/val.csv`
- `backend/research/manifests/test.csv`
- `backend/research/manifests/summary.json`

## 2) Train transfer-learning models

```bash
python3 backend/research/scripts/train_transfer_model.py \
  --manifest-dir backend/research/manifests \
  --model-name mobilenet_v3_small \
  --epochs 15
```

```bash
python3 backend/research/scripts/train_transfer_model.py \
  --manifest-dir backend/research/manifests \
  --model-name efficientnet_b0 \
  --epochs 15
```

Each run writes to `backend/artifacts/checkpoints/<model>_<timestamp>/`.

## 3) Evaluate benchmark and select best model

```bash
python3 backend/research/scripts/evaluate_benchmark.py \
  --manifest-dir backend/research/manifests \
  --checkpoints-dir backend/artifacts/checkpoints \
  --output-dir backend/research/benchmarks
```

```bash
python3 backend/research/scripts/select_best_model.py \
  --benchmark-summary backend/research/benchmarks/latest_summary.json \
  --artifacts-dir backend/artifacts
```

After this step, API inference will use:
- `backend/artifacts/best_model.keras`
- `backend/artifacts/class_names.json`

## 4) Inspect benchmark API endpoint

Run backend server and open:
- `GET /api/benchmark/latest`

## 5) Golden regression and latency checks

Populate `backend/research/golden_set/manifest.csv` with your local test images, then run:

```bash
python3 backend/research/scripts/run_golden_regression.py
```

Manifest columns:
- `image_path`
- `expected_food_name`
- `expected_calories` (optional)
- `expected_oil_grams` (optional)
- `max_calorie_delta`
- `max_oil_delta`

For p95 latency:

```bash
python3 backend/research/scripts/check_latency.py \
  --image /absolute/path/to/sample.jpg \
  --runs 15
```

# NutriVision Backend

Flask API for food image analysis with modular services:
- `classification.py`
- `nutrition.py`
- `oil.py`
- `health.py`
- `portion.py`
- `pipeline.py`

## Setup

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run API

```bash
python app.py
```

Endpoints:
- `GET /api/health`
- `POST /api/analyze`
- `GET /api/model-info`
- `GET /api/foods`
- `GET /api/benchmark/latest`

## Tests

```bash
cd backend
python3 -m unittest discover -s tests -p "test_*.py"
```

## Research Training/Evaluation

See:
- `backend/research/README.md`

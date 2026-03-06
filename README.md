# NutriVision Research MVP

NutriVision is a research-oriented web app that estimates:
- food class
- calories and nutrition
- oil content
- health class (healthy/moderate/unhealthy)
- portion-control recommendation

from a single food platter image.

## Project Structure

- `backend/`: Flask API and ML/nutrition estimation pipeline
- `frontend/`: React + Vite web UI
- `docs/`: architecture, report template, demo script, viva Q&A

## Quick Start (Local Demo)

### 1) Backend

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

### 2) Frontend

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`.

## Benchmark / Research Workflow

Use scripts in:
- `backend/research/README.md`

Summary endpoint:
- `GET http://localhost:5000/api/benchmark/latest`

## Deliverables

- Architecture diagram: `docs/ARCHITECTURE.md`
- Research report template: `docs/RESEARCH_REPORT_TEMPLATE.md`
- Demo script: `docs/DEMO_SCRIPT.md`
- Viva Q&A: `docs/VIVA_QA.md`

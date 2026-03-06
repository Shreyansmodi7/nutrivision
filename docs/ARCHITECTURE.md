# NutriVision Architecture

```mermaid
flowchart LR
    A["User Uploads Plate Image"] --> B["React Frontend (Vite)"]
    B --> C["Flask API /api/analyze"]
    C --> D["Classifier: Transfer Learning or Deterministic Fallback"]
    D --> E["Nutrition Mapper (SQLite profile + serving)"]
    D --> F["Oil Estimator (visual signals + cooking prior)"]
    E --> G["Health Classifier (weighted rules)"]
    F --> G
    G --> H["Portion Recommender"]
    H --> I["JSON Response (nutrition, oil, health, portion, meta)"]
    I --> B
```

## Modules

- `backend/classification.py`: food prediction.
- `backend/nutrition.py`: profile lookup + macro/calorie math.
- `backend/oil.py`: oil estimate + uncertainty.
- `backend/health.py`: healthy/moderate/unhealthy scoring.
- `backend/portion.py`: serving recommendation.
- `backend/pipeline.py`: orchestration.
- `backend/app.py`: Flask routes.

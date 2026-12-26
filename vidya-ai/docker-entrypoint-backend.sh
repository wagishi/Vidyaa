#!/bin/sh
set -e

mkdir -p /app/data/uploads /app/data/vector_store /app/app/ml/artifacts

# Ensure SQLite tables exist on the mounted volume
python -m app.database.init_db

# Train the synthetic/demo attendance risk model on first boot if missing
if [ ! -f /app/app/ml/artifacts/attendance_risk_model.joblib ]; then
    echo "Training attendance risk demo model..."
    python -m app.ml.train
fi

exec uvicorn app.main:app --host 0.0.0.0 --port 8000

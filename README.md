# churn-api · Learn Docker in 1 Hour

Practice project for the video "Learn Docker in 1 Hour – Zero to Advanced".

    docker build -t churn-api:1.0 .
    docker run -d -p 8000:8000 --name api churn-api:1.0
    curl --json '{"months_active": 4, "support_tickets": 2, "monthly_spend": 35}' localhost:8000/predict

    docker compose up -d                  # API + Redis

Files
- train.py            trains the scikit-learn churn model -> model.joblib
- train_cli.py        same, with a --max-iter option (used by Dockerfile.train)
- main.py             FastAPI app: /health and /predict (counts predictions in Redis if available)
- requirements.txt    pinned library versions
- Dockerfile          the course Dockerfile (dependencies first, code last)
- Dockerfile.multi    multi-stage build
- Dockerfile.secure   non-root user + healthcheck
- Dockerfile.train    training job: ENTRYPOINT + CMD
- compose.yaml        API + Redis with healthcheck and a named volume

model.joblib is included (trained with scikit-learn 1.10.0). To retrain it inside Docker:
`docker run --rm -v "$(pwd)":/app -w /app python:3.12-slim sh -c "pip install -r requirements.txt && python train.py"`

import os
import joblib
import redis
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()
model = joblib.load(os.getenv("MODEL_PATH", "model.joblib"))
cache = redis.Redis(host=os.getenv("REDIS_HOST", "redis"), port=6379)

class Customer(BaseModel):
    months_active: int
    support_tickets: int
    monthly_spend: float

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(c: Customer):
    x = [[c.months_active, c.support_tickets, c.monthly_spend]]
    p = model.predict_proba(x)[0][1]
    try:
        n = cache.incr("predictions")
    except redis.RedisError:
        n = None                      # still works without Redis
    return {"churn_probability": round(float(p), 2), "total_predictions": n}

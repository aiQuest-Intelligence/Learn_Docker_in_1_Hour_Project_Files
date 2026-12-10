import argparse, joblib
from sklearn.linear_model import LogisticRegression

p = argparse.ArgumentParser()
p.add_argument("--max-iter", type=int, default=1000)
args = p.parse_args()

X = [[24, 0, 80], [3, 5, 20], [12, 1, 60], [2, 4, 15],
     [36, 0, 95], [5, 3, 30], [18, 2, 70], [1, 6, 10],
     [8, 2, 40], [14, 3, 35], [6, 1, 55], [20, 4, 25]]
y = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
model = LogisticRegression(max_iter=args.max_iter).fit(X, y)
joblib.dump(model, "model.joblib")
print(f"max_iter={args.max_iter} · training accuracy: {model.score(X, y)}")

import joblib
from sklearn.linear_model import LogisticRegression

# features: months_active, support_tickets, monthly_spend
X = [[24, 0, 80], [3, 5, 20], [12, 1, 60], [2, 4, 15],
     [36, 0, 95], [5, 3, 30], [18, 2, 70], [1, 6, 10],
     [8, 2, 40], [14, 3, 35], [6, 1, 55], [20, 4, 25]]
y = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1]     # 1 = churned

model = LogisticRegression(max_iter=1000).fit(X, y)
joblib.dump(model, "model.joblib")
print("model saved, training accuracy:", model.score(X, y))

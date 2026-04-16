import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import joblib # type: ignore

# load
X = pd.read_csv("X.csv")
y = pd.read_csv("y.csv").values.ravel()

# split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# scale
scaler = MinMaxScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ================= MODELS =================
models = {
    "KNN": KNeighborsClassifier(n_neighbors=11),
    "Logistic": LogisticRegression(max_iter=1000),
    "RandomForest": RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        min_samples_split=5,
        random_state=42
    )
}

best_model = None
best_acc = 0

print("\n=== SO SÁNH MODEL ===")

for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    acc = accuracy_score(y_test, pred)

    print(f"{name}: {acc:.4f}")

    if acc > best_acc:
        best_acc = acc
        best_model = model

# save
joblib.dump(best_model, "model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("\n✔ Best model saved:", best_model)
print("✔ Accuracy:", best_acc)
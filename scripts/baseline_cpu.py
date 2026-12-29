"""Modul 2a • Uji operasi CPU dan Random Forest."""
from pathlib import Path
import platform
import time
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

print("Python", platform.python_version(), "NumPy", np.__version__,
      "pandas", pd.__version__, "scikit-learn", sklearn.__version__)
rng = np.random.default_rng(42)
x = rng.random((1000, 1000))
start = time.perf_counter()
z = x @ x
print("Perkalian matriks CPU", z.shape, "waktu (s)", round(time.perf_counter()-start, 4))
print("Rerata hasil", round(z.mean(), 6))
root = Path(__file__).resolve().parents[1]
csv = root / "data/raw/crop_recommendation.csv"
if not csv.is_file():
    raise FileNotFoundError("Simpan dataset di data/raw/crop_recommendation.csv")
data = pd.read_csv(csv)
X = data[["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]]
y = data["label"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
model = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)
pred = model.predict(X_test)
print("Latih", len(y_train), "Uji", len(y_test))
print("Accuracy", accuracy_score(y_test, pred))
print(classification_report(y_test, pred, digits=5, zero_division=0))

# Simpan prediksi di komputer agar bisa dibandingkan pada latihan berikutnya.
reports = root / "reports"
reports.mkdir(exist_ok=True)
pd.DataFrame({"actual": y_test, "predicted": pred}).to_csv(
    reports / "modul_2a_predictions.csv", index=False
)

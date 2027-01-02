# %% [markdown]
# # Modul 6 · Menyimpan dan menguji model tanaman
#
# Gunakan pengaturan terbaik dari Modul 5. Setelah model dilatih ulang, periksa apakah hasil prediksinya tetap sama saat dibuka kembali.

# %% [markdown]
# ## C · Menyiapkan folder
#
# Gunakan lingkungan Python yang sama dengan Modul 5.

# %%
from pathlib import Path
import sys, json, hashlib, platform, warnings
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import sklearn
import joblib
from IPython.display import display
import shutil
from tempfile import TemporaryDirectory
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

RANDOM_STATE = 42
FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
TARGET = "label"

cwd = Path.cwd().resolve()
PROJECT_DIR = next(
    (p for p in [cwd, *cwd.parents] if (p / "data" / "raw").exists()),
    cwd
)
DATA_PATH = PROJECT_DIR / "data" / "raw" / "crop_recommendation.csv"
REPORT_DIR = PROJECT_DIR / "reports"
MODEL_DIR = PROJECT_DIR / "models"
REPORT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

TUNING_METADATA_PATH = REPORT_DIR / "hyperparameter_tuning_metadata.json"
TEST_METRICS_PATH = REPORT_DIR / "tuned_model_test_metrics.csv"
MODEL_PATH = MODEL_DIR / "crop_recommendation_model.joblib"
METADATA_PATH = MODEL_DIR / "model_metadata.json"
SCHEMA_PATH = MODEL_DIR / "feature_schema.json"
MODEL_CARD_PATH = MODEL_DIR / "model_card.md"

print("Python:", sys.version.split()[0])
print("Pandas:", pd.__version__, "| NumPy:", np.__version__)
print("Scikit-learn:", sklearn.__version__, "| Joblib:", joblib.__version__)
print("Project:", PROJECT_DIR)
print("Dataset:", DATA_PATH, DATA_PATH.exists())

# %% [markdown]
# ## D · Memeriksa berkas
#
# Siapkan dataset, pengaturan terbaik dan nilai pengujian dari Modul 5.

# %%
required = {
    "dataset": DATA_PATH,
    "metadata Modul 5": TUNING_METADATA_PATH,
    "metrik test Modul 5": TEST_METRICS_PATH
}
missing = [name for name, path in required.items() if not path.exists()]
if missing:
    detail = "\n".join(f"  {name}: {path}" for name, path in required.items() if not path.exists())
    raise FileNotFoundError(
        "Prasyarat belum lengkap. Jalankan Modul 5 sampai selesai.\n" + detail
    )
print("Semua prasyarat ditemukan.")

# %% [markdown]
# ## E · Membaca hasil Modul 5
#
# Model dan pengaturannya harus cocok dengan catatan pengujian.

# %%
with open(TUNING_METADATA_PATH, "r", encoding="utf-8") as f:
    tuning_metadata = json.load(f)
module5_test_metrics = pd.read_csv(TEST_METRICS_PATH)

for key in ["base_model_selected_from_module4", "best_params", "best_cv_f1_macro", "features", "target"]:
    if key not in tuning_metadata:
        raise KeyError(f"Metadata Modul 5 tidak memiliki key: {key}")

best_model_name = tuning_metadata["base_model_selected_from_module4"]
best_params = tuning_metadata["best_params"]
best_cv_f1_macro = float(tuning_metadata["best_cv_f1_macro"])

assert tuning_metadata["features"] == FEATURES
assert tuning_metadata["target"] == TARGET

print("Model terbaik:", best_model_name)
print("Best CV F1 macro:", best_cv_f1_macro)
print("Best parameters:")
print(json.dumps(best_params, indent=2))
print("\nMetrik test Modul 5:")
display(module5_test_metrics)
if len(module5_test_metrics) != 1:
    raise ValueError("Periksa jumlah baris metrik Modul 5.")
m5 = module5_test_metrics.iloc[0]
if m5.selected_model != best_model_name or not np.isclose(m5.best_cv_f1_macro, best_cv_f1_macro):
    raise ValueError("Model atau skor validasi Modul 5 berbeda.")
for key in ("accuracy", "precision_macro", "recall_macro", "f1_macro"):
    if not 0 <= m5[key] <= 1 or not np.isclose(m5[key], tuning_metadata["test_metrics"][key]):
        raise ValueError(f"Metrik tidak cocok: {key}")

# %% [markdown]
# ## F · Menyusun kembali model
#
# Gabungkan persiapan data dan model dalam satu alur agar cara mengolah masukan tetap sama.

# %%
if best_model_name == "Decision Tree":
    final_pipeline = Pipeline([
        ("model", DecisionTreeClassifier(random_state=RANDOM_STATE))
    ])
elif best_model_name == "Random Forest":
    final_pipeline = Pipeline([
        ("model", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1))
    ])
elif best_model_name == "KNN":
    final_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", KNeighborsClassifier())
    ])
elif best_model_name == "SVM":
    final_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVC())
    ])
else:
    raise ValueError(f"Nama model tidak dikenal: {best_model_name}")

final_pipeline.set_params(**best_params)
print(final_pipeline)

# %% [markdown]
# ## G · Memeriksa data
#
# Gunakan tujuh kolom angka dalam urutan yang sama. Tolak data kosong atau tak hingga.

# %%
df = pd.read_csv(DATA_PATH)
required_columns = FEATURES + [TARGET]
missing_columns = sorted(set(required_columns) - set(df.columns))
if missing_columns:
    raise ValueError(f"Kolom dataset tidak lengkap: {missing_columns}")
if df[required_columns].isna().any().any():
    raise ValueError("Dataset mengandung missing value. Lakukan investigasi terlebih dahulu.")

X_final = df[FEATURES].copy()
y_final = df[TARGET].astype(str).copy()
for col in FEATURES:
    X_final[col] = pd.to_numeric(X_final[col], errors="raise")
if not np.isfinite(X_final.to_numpy(dtype=float)).all():
    raise ValueError("Ditemukan nilai NaN atau infinity pada fitur.")
if y_final.nunique() < 2:
    raise ValueError("Target harus memiliki minimal dua kelas.")

print("Dataset:", df.shape)
print("Fitur:", FEATURES)
print("Jumlah kelas:", y_final.nunique())
display(y_final.value_counts().sort_index().to_frame("jumlah"))
if len(df) != int(m5.n_train + m5.n_test):
    raise ValueError("Jumlah baris berbeda dari data Modul 5.")

# %% [markdown]
# ## H · Melatih ulang
#
# Model belajar dari semua baris. Nilai uji tetap mengacu pada Modul 5 karena data uji kini ikut dipakai untuk belajar.

# %%
training_started = datetime.now(timezone.utc)
final_pipeline.fit(X_final, y_final)
training_finished = datetime.now(timezone.utc)
training_duration = (training_finished - training_started).total_seconds()

print("Final training selesai.")
print("Mulai UTC :", training_started.isoformat())
print("Selesai UTC:", training_finished.isoformat())
print(f"Durasi: {training_duration:.3f} detik")
print("Jumlah sampel:", len(X_final))
print("Kelas:", list(map(str, final_pipeline.classes_)))

# %% [markdown]
# ## I · Menyimpan model
#
# Joblib menyimpan model beserta langkah pengolahan datanya.

# %%
joblib.dump(final_pipeline, MODEL_PATH, compress=3)
print("Model tersimpan:", MODEL_PATH)
print("Ukuran:", f"{MODEL_PATH.stat().st_size:,} bytes")

# %% [markdown]
# ## J · Mencatat isi model
#
# Simpan urutan dan rentang fitur, nama kelas, pengaturan, waktu pelatihan serta versi pustaka.

# %%
def json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj

feature_schema = {
    "feature_order": FEATURES,
    "target": TARGET,
    "feature_types": {c: "numeric" for c in FEATURES},
    "training_min": {c: float(X_final[c].min()) for c in FEATURES},
    "training_max": {c: float(X_final[c].max()) for c in FEATURES},
    "training_mean": {c: float(X_final[c].mean()) for c in FEATURES},
    "training_median": {c: float(X_final[c].median()) for c in FEATURES},
    "classes": sorted(y_final.unique().tolist())
}

final_metadata = {
    "project": "Crop Recommendation AI",
    "artifact_name": MODEL_PATH.name,
    "artifact_format": "joblib",
    "model_stage": "finalized_for_deployment",
    "algorithm": best_model_name,
    "best_params": json_safe(best_params),
    "selection_metric": "f1_macro",
    "best_cv_f1_macro_module5": best_cv_f1_macro,
    "module5_test_metrics": json_safe(module5_test_metrics.iloc[0].to_dict()),
    "training": {
        "dataset_file": DATA_PATH.name,
        "n_samples": int(len(X_final)),
        "n_features": int(len(FEATURES)),
        "n_classes": int(y_final.nunique()),
        "random_state": RANDOM_STATE,
        "started_at_utc": training_started.isoformat(),
        "finished_at_utc": training_finished.isoformat(),
        "duration_seconds": float(training_duration)
    },
    "features": FEATURES,
    "target": TARGET,
    "classes": sorted(y_final.unique().tolist()),
    "runtime_versions": {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "joblib": joblib.__version__
    },
    "notes": [
        "Model dilatih kembali dengan seluruh data sesudah evaluasi.",
        "Gunakan metrik uji Modul 5 sebagai acuan.",
        "Prediksi data pelatihan tidak mengukur kinerja pada data baru.",
        "Hanya buka berkas Joblib dari sumber tepercaya."
    ]
}

SCHEMA_PATH.write_text(json.dumps(json_safe(feature_schema), indent=2), encoding="utf-8")
METADATA_PATH.write_text(json.dumps(json_safe(final_metadata), indent=2), encoding="utf-8")
print("Feature schema:", SCHEMA_PATH)
print("Metadata:", METADATA_PATH)

# %% [markdown]
# ## K · Menulis kartu model
#
# Kartu model merangkum kegunaan, hasil uji terdahulu dan batas penggunaan.

# %%
model_card = f'''# Model Card — Crop Recommendation AI

## Ringkasan
- Tahap persiapan aplikasi
- Algoritma: {best_model_name}
- Target: `{TARGET}`
- Fitur: {", ".join(FEATURES)}
- Jumlah sampel pelatihan akhir: {len(X_final)}
- Jumlah kelas: {y_final.nunique()}

## Hyperparameter terbaik
```json
{json.dumps(json_safe(best_params), indent=2)}
```

## Evaluasi independen Modul 5
Metrik berikut berasal dari data uji Modul 5, sebelum pelatihan ulang pada seluruh dataset.

```json
{json.dumps(json_safe(module5_test_metrics.iloc[0].to_dict()), indent=2)}
```

Best CV F1 macro Modul 5: {best_cv_f1_macro:.6f}

## Artefak
- `{MODEL_PATH.name}`
- `{METADATA_PATH.name}`
- `{SCHEMA_PATH.name}`

- `model_card.md`
- `SHA256SUMS.txt`

## Batasan
Buka hanya model dari sumber tepercaya. Model belajar dari dataset praktikum. Prediksi tidak otomatis menjadi rekomendasi agronomi tervalidasi. Validasi lapangan, lokasi, musim, kualitas data, dan penilaian ahli agronomi diperlukan sebelum penggunaan operasional.

## Lingkungan pelatihan
- Python: {sys.version.split()[0]}
- Scikit-learn: {sklearn.__version__}
- NumPy: {np.__version__}
- Pandas: {pd.__version__}
- Joblib: {joblib.__version__}
- Selesai dilatih (UTC): {training_finished.isoformat()}
'''
MODEL_CARD_PATH.write_text(model_card, encoding="utf-8")
print("Model Card:", MODEL_CARD_PATH)

# %% [markdown]
# ## L · Membuka kembali model
#
# Gunakan berkas yang baru dibuat sendiri. Uji satu contoh dari nilai tengah tiap fitur.

# %%
loaded_model = joblib.load(MODEL_PATH)
sample_input = pd.DataFrame(
    [{c: float(X_final[c].median()) for c in FEATURES}],
    columns=FEATURES
)
sample_prediction = loaded_model.predict(sample_input)
print("Input contoh:")
display(sample_input)
print("Prediksi:", str(sample_prediction[0]))

if hasattr(loaded_model, "predict_proba"):
    probability = loaded_model.predict_proba(sample_input)
    print("Probabilitas kelas tertinggi (indikatif):", float(np.max(probability[0])))
else:
    print("Model tidak menyediakan predict_proba; confidence tidak dihitung.")

assert len(sample_prediction) == 1
assert str(sample_prediction[0]) in set(y_final)
print("SMOKE TEST: PASS")
np.testing.assert_array_equal(final_pipeline.predict(X_final), loaded_model.predict(X_final))
print("Prediksi sebelum dan sesudah disimpan sama untuk", len(X_final), "baris.")

# %% [markdown]
# ## M · Membuat fungsi prediksi
#
# Masukan bisa berupa satu catatan atau tabel. Kolom tambahan diabaikan dengan peringatan. Skor keyakinan hanya petunjuk.

# %%
def predict_crop(input_data, model=None, feature_order=None):
    """Prediksi label tanaman dari dict atau pandas DataFrame."""
    estimator = loaded_model if model is None else model
    columns = feature_schema["feature_order"] if feature_order is None else list(feature_order)

    if isinstance(input_data, dict):
        frame = pd.DataFrame([input_data])
    elif isinstance(input_data, pd.DataFrame):
        frame = input_data.copy()
    else:
        raise TypeError("input_data harus berupa dictionary atau pandas DataFrame.")

    if columns != list(estimator.feature_names_in_):
        raise ValueError("Urutan fitur berbeda dari model.")
    if frame.empty or not frame.columns.is_unique:
        raise ValueError("Baris harus terisi dan nama kolom harus unik.")
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise ValueError(f"Fitur wajib belum tersedia: {missing}")

    extra = [c for c in frame.columns if c not in columns]
    if extra:
        warnings.warn(f"Kolom tambahan diabaikan: {extra}", UserWarning)

    frame = frame[columns].copy()
    for c in columns:
        try:
            frame[c] = pd.to_numeric(frame[c], errors="raise")
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Kolom {c} harus berisi angka.") from exc

    if frame.isna().any().any():
        raise ValueError("Input mengandung missing value.")
    if not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise ValueError("Input mengandung NaN atau infinity.")

    labels = estimator.predict(frame)
    results = []
    probabilities = estimator.predict_proba(frame) if hasattr(estimator, "predict_proba") else None

    for i, label in enumerate(labels):
        item = {"predicted_crop": str(label)}
        if probabilities is not None:
            item["confidence"] = float(np.max(probabilities[i]))
        results.append(item)
    return results


example_record = {c: float(X_final[c].median()) for c in FEATURES}
sample_result = predict_crop(example_record)[0]
print(sample_result)
assert sample_result["predicted_crop"] == sample_prediction[0]
assert predict_crop(dict(reversed(list(example_record.items()))))[0] == sample_result
assert json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))["feature_order"] == list(loaded_model.feature_names_in_) == FEATURES

# %% [markdown]
# ## N · Mencoba lima baris sekaligus
#
# Periksa urutan prediksi dengan membandingkan hasil satu per satu dan berkelompok.

# %%
batch_input = X_final.head(5).copy()
batch_results = predict_crop(batch_input)
batch_output = batch_input.reset_index(drop=True).copy()
batch_output["predicted_crop"] = [r["predicted_crop"] for r in batch_results]
batch_output["actual_label"] = y_final.head(5).reset_index(drop=True)
if batch_results and "confidence" in batch_results[0]:
    batch_output["confidence"] = [r["confidence"] for r in batch_results]
display(batch_output)
assert len(batch_results) == 5
for i, record in enumerate(batch_input.to_dict("records")):
    assert predict_crop(record)[0] == batch_results[i]
batch_output.to_csv(REPORT_DIR/"modul_6_batch.csv", index=False)

# %% [markdown]
# ## O · Menolak masukan yang salah
#
# Pastikan kolom hilang, teks, nilai kosong dan nilai tak hingga tidak diterima.

# %%
invalid_cases = {
    "missing_feature": {"N": 90, "P": 42},
    "non_numeric": {**example_record, "N": "bukan_angka"},
    "infinite_value": {**example_record, "N": float("inf")}
}
invalid_cases.update({
    "missing_value": {**example_record, "N": None},
    "wrong_type": [example_record],
})
rejected = {}
for name, payload in invalid_cases.items():
    try:
        predict_crop(payload)
    except (TypeError, ValueError) as exc:
        rejected[name] = str(exc)
        print(name, "DITOLAK", exc)
    else:
        raise AssertionError(f"Masukan tidak valid diterima: {name}")
with warnings.catch_warnings(record=True) as alerts:
    warnings.simplefilter("always")
    assert predict_crop({**example_record, "catatan": "uji"})[0] == sample_result
    assert any("tambahan" in str(w.message) for w in alerts)
print("Kolom ekstra diabaikan dengan peringatan.")

# %% [markdown]
# ## P · Memeriksa salinan berkas
#
# Bandingkan nilai SHA-256 berkas asli dan salinan. Nilai ini membantu mendeteksi perubahan isi.

# %%
def sha256_file(path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()

artifact_paths = [MODEL_PATH, METADATA_PATH, SCHEMA_PATH, MODEL_CARD_PATH]
checksum_lines = []
for path in artifact_paths:
    checksum = sha256_file(path)
    checksum_lines.append(f"{checksum}  {path.name}")
    print(path.name, checksum)

checksum_path = MODEL_DIR / "SHA256SUMS.txt"
checksum_path.write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")
print("Checksum:", checksum_path)
with TemporaryDirectory() as tmp:
    for path in artifact_paths:
        copy_path = Path(shutil.copy2(path, tmp))
        assert sha256_file(copy_path) == sha256_file(path)
    with copy_path.open("ab") as stream:
        stream.write(b"test")
    assert sha256_file(copy_path) != sha256_file(path)
print("Empat salinan cocok. Perubahan pada salinan sementara terdeteksi.")

# %% [markdown]
# ## Q · Memeriksa kelima berkas
#
# Pastikan setiap berkas terisi dan cocok dengan daftar SHA-256.

# %%
expected_artifacts = [
    MODEL_PATH, METADATA_PATH, SCHEMA_PATH, MODEL_CARD_PATH, checksum_path
]
for path in expected_artifacts:
    status = "OK" if path.exists() and path.stat().st_size > 0 else "FAIL"
    print(status, path)

assert all(p.exists() and p.stat().st_size > 0 for p in expected_artifacts)
saved = checksum_path.read_text(encoding="utf-8").splitlines()
assert saved == [f"{sha256_file(path)}  {path.name}" for path in artifact_paths]
checks = {
    "status": "PASSED", "smoke_test": "PASS", "sample": example_record,
    "prediction": sample_result, "batch": batch_results, "invalid_inputs": rejected,
    "reload_matches": len(X_final), "schema_ok": True, "extra_column_warning": True,
    "copies_checked": len(artifact_paths), "changed_copy_detected": True,
    "sizes": {path.name: path.stat().st_size for path in expected_artifacts}
}
(REPORT_DIR/"modul_6_checks.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
print("MODUL 6: FINALIZATION CHECK PASSED")

# %% [markdown]
# ## R · Berkas akhir
#
# Folder `models/` berisi model, catatan model, aturan masukan, kartu model, dan daftar SHA-256. Folder `reports/` menyimpan rincian pemeriksaan. Uji ini memeriksa fungsi model. Penggunaan di lahan baru masih memerlukan pengujian tersendiri.

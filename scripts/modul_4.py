# %% [markdown]
# # Modul 4 · Membandingkan empat model

# %%
from pathlib import Path
import sys, platform, json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn
from IPython.display import display
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

root = Path.cwd()
if root.name in ("notebooks", "scripts"):
    root = root.parent
data_path = root/"data/raw/crop_recommendation.csv"
R, D = root/"reports", root/"data/processed"
F = R/"figures"
for path in [R, D, F]:
    path.mkdir(parents=True, exist_ok=True)
print("Python", platform.python_version())
print(platform.release(), "• scikit-learn", sklearn.__version__)
print("Dataset tersedia:", data_path.is_file())
assert data_path.is_file(), "Simpan dataset di data/raw/crop_recommendation.csv"

# %% [markdown]
# ## Memeriksa kolom data

# %%
FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
SEED = 42
df = pd.read_csv(data_path)
assert list(df) == FEATURES + ["label"]
assert all(pd.api.types.is_numeric_dtype(df[c]) for c in FEATURES)
print("Ukuran:", df.shape, "Kelas:", df.label.nunique())
sns.set_theme(style="whitegrid", font_scale=.93)
def grafik(nama):
    plt.tight_layout()
    plt.savefig(F/f"{nama}.png", dpi=155, bbox_inches="tight", facecolor="white")
    plt.show()
    plt.close()

# %% [markdown]
# ## Membagi data
#
# Pisahkan nama tanaman dari ciri-cirinya. Jaga agar setiap jenis tanaman mendapat bagian yang sama untuk latihan dan pengujian.

# %%
assert (D/"train.csv").is_file() and (D/"test.csv").is_file(), "Jalankan Modul 3 dahulu."
assert df.notna().all().all() and np.isfinite(df[FEATURES]).all().all()
assert df.label.nunique() == 22 and not df.duplicated().any()
X, y = df[FEATURES].copy(), df.label.astype(str).copy()
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=.2, random_state=SEED, stratify=y)
assert set(X_train.index).isdisjoint(X_test.index)
print("Latih", X_train.shape, y_train.shape, "Uji", X_test.shape, y_test.shape)
display(pd.DataFrame({"total":y.value_counts(), "latih":y_train.value_counts(),
                      "uji":y_test.value_counts(), "proporsi_uji":y_test.value_counts(normalize=True)}).sort_index())
for bagian, sampel in [("train", X_train), ("test", X_test)]:
    assert pd.read_csv(D/f"{bagian}.csv").row_id.tolist() == sampel.index.tolist()
print("Indeks sama dengan Modul 3.")

# %% [markdown]
# ## Modul 4a · Urutan kerja
#
# Mulai dari model awal Modul 3. Pilih satu dari empat model, lalu coba beberapa pengaturannya di Modul 5.
#
# ## Modul 4b · Membandingkan model
#
# Bagi data latihan menjadi lima bagian. Setiap bagian mendapat giliran untuk menilai model. Pilih model berdasarkan rata-rata F1, yaitu nilai yang memperhitungkan ketepatan dan kelengkapan prediksi tiap kelas.
#
# KNN dan SVM memakai jarak. Samakan skala ciri tanaman dari data latihan di setiap putaran agar angka besar tidak mendominasi.

# %%
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
models = {
    "Decision Tree": Pipeline([("model",DecisionTreeClassifier(random_state=SEED))]),
    "Random Forest": Pipeline([("model",RandomForestClassifier(
        n_estimators=200,random_state=SEED,n_jobs=1))]),
    "KNN": Pipeline([("scaler",StandardScaler()),("model",KNeighborsClassifier(n_neighbors=5))]),
    "SVM": Pipeline([("scaler",StandardScaler()),("model",SVC(kernel="rbf",C=1.,gamma="scale"))])
}
cv = StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED)
cv_info = dict(strategy="StratifiedKFold",n_splits=5,shuffle=True,random_state=SEED)
meta = dict(dataset="data/raw/crop_recommendation.csv",features=FEATURES,target="label",
            split=dict(test_size=.2,random_state=SEED,stratify=True),
            python=platform.python_version(),sklearn=sklearn.__version__,pandas=pd.__version__)

# %%
scoring = ["accuracy","precision_macro","recall_macro","f1_macro"]
rows, folds = [], []
for key, pipe in models.items():
    scores = cross_validate(pipe,X_train,y_train,cv=cv,scoring=scoring,n_jobs=-1,
                            error_score="raise",return_train_score=False)
    row = {"model":key}
    for metric in scoring:
        v = scores["test_"+metric]
        row["cv_"+metric+"_mean"] = v.mean()
        row["cv_"+metric+"_std"] = v.std()
    rows.append(row)
    for i in range(5):
        folds.append({"model":key,"fold":i+1,**{m:scores["test_"+m][i] for m in scoring}})
cv_table = pd.DataFrame(rows).sort_values("cv_f1_macro_mean",ascending=False).reset_index(drop=True)
display(cv_table)
cv_table.to_csv(R/"model_comparison_cv.csv",index=False)
pd.DataFrame(folds).to_csv(R/"cv_folds.csv",index=False)

# %%
fig, ax = plt.subplots(figsize=(9,3.4))
ax.errorbar(cv_table.cv_f1_macro_mean,cv_table.model,xerr=cv_table.cv_f1_macro_std,
            fmt="o",color="#157466",capsize=5,ms=8)
ax.invert_yaxis()
ax.set_xlabel("F1 makro rata-rata ± satu simpangan baku antar-fold")
ax.set_xlim(min(.90,(cv_table.cv_f1_macro_mean-cv_table.cv_f1_macro_std).min()-.01),1.005)
grafik("perbandingan_cv")

# %%
nama = cv_table.iloc[0].model
print("F1 makro rata-rata tertinggi:",nama,cv_table.iloc[0].cv_f1_macro_mean)
print("Selisih dari urutan kedua:",cv_table.iloc[0].cv_f1_macro_mean-cv_table.iloc[1].cv_f1_macro_mean)
model = models[nama].fit(X_train,y_train)
prefix = "selected_model_test"

# %% [markdown]
# ## Menguji prediksi
#
# Bandingkan prediksi dengan nama tanaman yang sebenarnya. Pada tabel, baris menunjukkan nama asli dan kolom menunjukkan tebakan model.

# %%
pred = model.predict(X_test)
hasil = pd.DataFrame({"actual": y_test.to_numpy(), "predicted": pred})
lap = classification_report(y_test, pred, output_dict=True, zero_division=0)
kelas = sorted(y.unique())
per_kelas = pd.DataFrame(lap).T.loc[kelas]
macro = lap["macro avg"]
metrik = {"selected_model": nama, "accuracy": accuracy_score(y_test, pred),
          "precision_macro": macro["precision"], "recall_macro": macro["recall"],
          "f1_macro": macro["f1-score"], "n_train": len(y_train),
          "n_test": len(y_test), "random_state": SEED}

display(pd.DataFrame([metrik]))
print(classification_report(y_test, pred, digits=5, zero_division=0))
print("Benar:", (hasil.actual == hasil.predicted).sum(), "dari", len(hasil))

# %%
cm = pd.DataFrame(confusion_matrix(y_test, pred, labels=kelas), index=kelas, columns=kelas)
plt.figure(figsize=(11,9.3))
sns.heatmap(cm, mask=cm.eq(0), annot=True, fmt="d", cmap="BuGn", vmin=0,
            cbar=False, square=True, linewidths=.45, linecolor="#d5e3e0",
            annot_kws={"fontsize":11}, xticklabels=True, yticklabels=True)
plt.xticks(rotation=90)
plt.yticks(rotation=0)
plt.xlabel("Prediksi")
plt.ylabel("Aktual")
plt.title(f"Modul 4 • {nama}", pad=12)
grafik(prefix+"_confusion")
salah = hasil.loc[hasil.actual != hasil.predicted].copy()
salah.insert(0,"row_id", X_test.index[salah.index])
display(salah)
print("Kelas dengan F1 sempurna:", ", ".join(per_kelas.index[per_kelas["f1-score"] == 1]))
for (asal, tujuan), n in salah.value_counts(["actual","predicted"]).items():
    print(f"{asal} → {tujuan}: {n} dari {cm.loc[asal].sum()} sampel {asal}. "
          f"Recall {asal} {per_kelas.loc[asal,'recall']:.2%}, precision {tujuan} {per_kelas.loc[tujuan,'precision']:.2%}.")

# %%
hasil.to_csv(R/f"{prefix}_predictions.csv", index=False)
pd.DataFrame([metrik]).to_csv(R/f"{prefix}_metrics.csv", index=False)
per_kelas.to_csv(R/f"{prefix}_classification.csv", index_label="label")
cm.to_csv(R/f"{prefix}_confusion.csv", index_label="actual")
salah.to_csv(R/f"{prefix}_errors.csv", index=False)

# %%
meta.update(cross_validation=cv_info,selection_metric="f1_macro_mean",selected_model=nama,
            test_metrics=metrik,parameters={k:str(v) for k,v in models.items()})
(R/"model_experiment_metadata.json").write_text(json.dumps(meta,indent=2),encoding="utf8")
baseline = pd.read_csv(R/"baseline_metrics.csv")
banding = pd.concat([baseline[scoring],pd.DataFrame([metrik])[scoring]],ignore_index=True)
banding.index = ["Modul 3","Modul 4"]
display(banding)
print("Prediksi yang berubah:",(hasil.predicted!=pd.read_csv(R/"baseline_predictions.csv").predicted).sum())

# %% [markdown]
# Bandingkan dengan model awal Modul 3 pada data uji yang sama. Penggunaan di lapangan masih perlu diuji di lokasi dan musim lain.

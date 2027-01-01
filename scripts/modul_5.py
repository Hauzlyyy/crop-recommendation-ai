# %% [markdown]
# # Modul 5 · Mencari pengaturan model terbaik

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
# ## Memilih model dari Modul 4
#
# Gunakan nilai rata-rata dari lima putaran pada data latihan. Simpan data uji sampai pilihan selesai.

# %%
assert (R/"model_comparison_cv.csv").is_file(), "Jalankan Modul 4 dahulu."
tabel = pd.read_csv(R/"model_comparison_cv.csv").sort_values("cv_f1_macro_mean",ascending=False)
display(tabel)
nama = tabel.iloc[0].model
print("Kandidat:",nama)

# %% [markdown]
# ## Menyiapkan pilihan pengaturan
#
# Coba semua gabungan pengaturan untuk model terpilih. Setiap gabungan dinilai lima kali.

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
from sklearn.model_selection import ParameterGrid
opsi = {
    "Decision Tree":dict(criterion=["gini","entropy"],max_depth=[None,5,10,20],
                         min_samples_split=[2,5,10],min_samples_leaf=[1,2,4]),
    "Random Forest":dict(n_estimators=[100,200],max_depth=[None,15],
                         min_samples_split=[2,5],min_samples_leaf=[1,2]),
    "KNN":dict(n_neighbors=[3,5,7,9,11],weights=["uniform","distance"],p=[1,2]),
    "SVM":dict(kernel=["rbf","linear"],C=[.1,1,10,50],gamma=["scale","auto"])
}
grid = {"model__"+k:v for k,v in opsi[nama].items()}
n_kombinasi = len(ParameterGrid(grid))
display(pd.DataFrame(grid.items(),columns=["Hyperparameter","Nilai kandidat"]))
print(n_kombinasi, "kombinasi × 5 fold =", n_kombinasi*5, "fit validasi dan 1 refit akhir")

# %%
search = GridSearchCV(models[nama],grid,scoring="f1_macro",cv=cv,n_jobs=-1,
                      refit=True,verbose=1,return_train_score=False,error_score="raise")
start = time.perf_counter()
search.fit(X_train,y_train)
duration = time.perf_counter()-start
model = search.best_estimator_
print("Waktu pencarian dan refit (detik)",round(duration,3))
print("F1 makro CV terbaik",search.best_score_)
print("Parameter terbaik",search.best_params_)
print(model)

# %% [markdown]
# ## Membandingkan 15 pilihan teratas
#
# Perhatikan nilai rata-rata dan seberapa besar nilainya berubah di tiap putaran.

# %%
raw = pd.DataFrame(search.cv_results_)
cols = ["rank_test_score","mean_test_score","std_test_score","mean_fit_time","mean_score_time","params"]
ranked = raw[cols].sort_values("rank_test_score",kind="stable").reset_index(drop=True)
with pd.option_context("display.max_colwidth",None):
    display(ranked.head(15))
print("Jumlah konfigurasi peringkat pertama:", (ranked.rank_test_score==1).sum())
ranked.to_csv(R/"hyperparameter_tuning_results.csv",index=False)
raw.to_csv(R/"tuning_per_fold.csv",index=False)
prefix = "tuned_model_test"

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
metrik["best_cv_f1_macro"] = float(search.best_score_)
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
plt.title(f"Modul 5 • {nama} setelah optimasi", pad=12)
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

# %% [markdown]
# ## Membandingkan prediksi sebelum dan sesudah perubahan

# %%
m4 = pd.read_csv(R/"selected_model_test_metrics.csv").iloc[0]
m4_pred = pd.read_csv(R/"selected_model_test_predictions.csv")
assert hasil.actual.equals(m4_pred.actual)
kolom = ["accuracy","precision_macro","recall_macro","f1_macro"]
banding = pd.DataFrame([m4.to_dict(),metrik],index=["Modul 4","Modul 5"])[kolom]
banding.loc["Selisih"] = banding.iloc[1]-banding.iloc[0]
display(banding)
banding.to_csv(R/"perbandingan_4_5.csv",index_label="tahap")
print("Jumlah prediksi berubah:",(hasil.predicted != m4_pred.predicted).sum())
print("Semua metrik meningkat:", bool((banding.loc["Selisih"]>1e-12).all()))
print("Perubahan F1 makro CV:",search.best_score_-tabel.iloc[0].cv_f1_macro_mean)

# %%
meta.update(base_model_selected_from_module4=nama,selection_metric="f1_macro",
            cv=cv_info,search_space=grid,n_combinations=n_kombinasi,cv_fits=n_kombinasi*search.n_splits_,refit=True,
            elapsed_seconds=duration,best_params=search.best_params_,
            best_cv_f1_macro=float(search.best_score_),test_metrics=metrik,
            warning="Gunakan data uji hanya untuk evaluasi akhir. Jangan menyesuaikan grid dengan hasil uji.")
(R/"hyperparameter_tuning_metadata.json").write_text(json.dumps(meta,indent=2),encoding="utf8")
print("Tabel tersimpan di folder reports.")

# %% [markdown]
# ## Menilai perubahan
#
# Periksa apakah lebih banyak tebakan yang benar. Jangan mengubah pengaturan lagi berdasarkan data uji.

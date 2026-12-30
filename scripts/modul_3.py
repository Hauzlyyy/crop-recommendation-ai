# %% [markdown]
# # Modul 3 · Memeriksa data tanaman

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
# ## Membaca data dan memeriksa kolom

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

# %%
df.info()
display(df.head(), df.tail(), df.sample(5, random_state=42))

# %% [markdown]
# Periksa awal, akhir, dan beberapa baris acak untuk memastikan data terbaca dengan benar.
#
# ## Memeriksa data kosong dan baris yang sama

# %%
stat = df[FEATURES].describe().T
stat.insert(0,"tipe",df[FEATURES].dtypes.astype(str))
q = pd.DataFrame({"tipe":df.dtypes.astype(str), "kosong":df.isna().sum(),
                  "persen_kosong":df.isna().mean()*100,"unik":df.nunique()})
cek = pd.DataFrame([{"baris":len(df), "kolom":df.shape[1],"duplikat":df.duplicated().sum(),
                     "sel_kosong":df.isna().sum().sum()}])
display(stat, df.label.describe(), q, cek)
stat.to_csv(R/"statistik.csv")
q.to_csv(R/"kualitas.csv")
cek.to_csv(R/"duplikasi.csv", index=False)

# %%
jumlah = df.label.value_counts().sort_index()
display(jumlah.to_frame("jumlah"))
jumlah.to_csv(R/"distribusi_kelas.csv")
print("Seimbang:", jumlah.nunique()==1, "• Sampel per kelas:", jumlah.unique())
plt.figure(figsize=(12,4))
jumlah.plot.bar(color="#147668",width=.73)
plt.ylabel("Jumlah sampel")
plt.xlabel("")
plt.xticks(rotation=50, ha="right")
grafik("kelas")

# %%
fig,axes = plt.subplots(2,4,figsize=(13,6))
for ax, kol in zip(axes.flat,FEATURES):
    ax.hist(df[kol],bins=20,color="#147668",edgecolor="white")
    ax.set_title(kol)
axes.flat[-1].axis("off")
axes.flat[-1].text(.05,.6,"20 interval per fitur\nSumbu Y = jumlah sampel",fontsize=12)
grafik("histogram")

# %%
corr = df[FEATURES].corr()
corr.to_csv(R/"korelasi.csv")
plt.figure(figsize=(8,5.4))
sns.heatmap(corr,annot=True,fmt=".2f",cmap="vlag",center=0,vmin=-1,vmax=1,
            square=True,xticklabels=True,yticklabels=True)
plt.xticks(rotation=35,ha="right")
plt.yticks(rotation=0)
grafik("korelasi")

# %% [markdown]
# ## Mencari nilai yang jauh dari kebanyakan data
#
# Gunakan jarak antara kuartil bawah dan kuartil atas (IQR) untuk menandai nilai yang perlu diperiksa.

# %%
angka = df[FEATURES]
q1, q3 = angka.quantile(.25), angka.quantile(.75)
iqr = q3-q1
low, high = q1-1.5*iqr, q3+1.5*iqr
flags = (angka < low) | (angka > high)
ringkas = pd.DataFrame({"lower_bound":low, "upper_bound":high,"outlier_count":flags.sum()})
display(ringkas, df.loc[flags.K,"label"].value_counts())
ringkas.to_csv(R/"iqr.csv")
flags.to_csv(D/"indikasi_iqr.csv",index_label="row_id")

# %% [markdown]
# Nilai yang jauh dari kebanyakan data bisa saja wajar untuk tanaman tertentu. Tandai tanpa menghapus barisnya.

# %% [markdown]
# ## Membagi data
#
# Pisahkan nama tanaman dari ciri-cirinya. Jaga agar setiap jenis tanaman mendapat bagian yang sama untuk latihan dan pengujian.

# %%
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
    df.loc[sampel.index].to_csv(D/f"{bagian}.csv",index_label="row_id")

# %% [markdown]
# ## Melatih model awal
#
# Random Forest menggabungkan keputusan banyak pohon untuk menebak jenis tanaman.

# %%
prefix, nama = "baseline", "RandomForestClassifier"
model = RandomForestClassifier(n_estimators=200, random_state=SEED,n_jobs=-1)
model.fit(X_train,y_train)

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
metrik = {"model": nama, "accuracy": accuracy_score(y_test, pred),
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
plt.title("Modul 3 • Random Forest dengan 200 pohon", pad=12)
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
if (R/"modul_2a_predictions.csv").exists():
    pd.testing.assert_frame_equal(hasil,pd.read_csv(R/"modul_2a_predictions.csv"))
    print("Seluruh prediksi konsisten dengan Modul 2a.")

# %% [markdown]
# Periksa tanaman yang sering tertukar. Gunakan nomor baris untuk melihat kembali data aslinya.

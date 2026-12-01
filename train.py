# %% [markdown]
# # Prediksi Konsumsi Energi Listrik Rumah Tangga Berdasarkan Pola Penggunaan Historis Menggunakan Linear Regression
# Dataset: UCI Individual Household Electric Power Consumption (Kaggle: uciml/electric-power-consumption-data-set)

# %%
import glob, os, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# %% [markdown]
# ## 1. Memuat dataset

# %%
try:
    import kagglehub
    path = kagglehub.dataset_download("uciml/electric-power-consumption-data-set")
except ImportError:
    path = os.environ.get("DATA_DIR", ".")
print("Path to dataset files:", path)

file_path = glob.glob(os.path.join(path, "**", "household_power_consumption.txt"), recursive=True)[0]
df = pd.read_csv(file_path, sep=";", na_values=["?", ""], low_memory=False)
df["datetime"] = pd.to_datetime(df["Date"] + " " + df["Time"], format="%d/%m/%Y %H:%M:%S")
df = df.drop(columns=["Date", "Time"]).set_index("datetime").sort_index()
df = df.astype(float)
print(df.shape)
print(df.head())

# %% [markdown]
# ## 2. Eksplorasi dan pembersihan data

# %%
print(df.describe().T)
print("Jumlah nilai hilang per kolom:\n", df.isna().sum())

# %% [markdown]
# ## 3. Agregasi per jam
# Target: rata-rata Global_active_power (kW) per jam.

# %%
hourly = df["Global_active_power"].resample("h").mean()
hourly = hourly.interpolate(limit=24).dropna()
hourly = hourly.rename("gap_kw").to_frame()
print(hourly.shape, hourly.index.min(), hourly.index.max())

hourly["gap_kw"].iloc[:24*14].plot(figsize=(10, 3), title="Konsumsi listrik per jam (14 hari pertama)")
plt.ylabel("kW"); plt.tight_layout(); plt.show()

# %% [markdown]
# ## 4. Rekayasa fitur (pola penggunaan historis)

# %%
FEATURES = ["lag_1", "lag_2", "lag_3", "lag_24", "lag_168", "roll_24", "hour", "dayofweek", "month", "is_weekend"]

def make_features(s: pd.Series) -> pd.DataFrame:
    d = s.to_frame("gap_kw")
    for k in (1, 2, 3, 24, 168):
        d[f"lag_{k}"] = s.shift(k)
    d["roll_24"] = s.shift(1).rolling(24).mean()
    d["hour"] = d.index.hour
    d["dayofweek"] = d.index.dayofweek
    d["month"] = d.index.month
    d["is_weekend"] = (d.index.dayofweek >= 5).astype(int)
    return d

# jam yang hilang pada indeks dibuat eksplisit agar lag sesuai waktu sebenarnya
full = hourly["gap_kw"].asfreq("h")
data = make_features(full).dropna()
print(data.shape)

# %% [markdown]
# ## 5. Pembagian data kronologis (80% latih, 20% uji)

# %%
split = int(len(data) * 0.8)
train, test = data.iloc[:split], data.iloc[split:]
X_train, y_train = train[FEATURES], train["gap_kw"]
X_test, y_test = test[FEATURES], test["gap_kw"]
print("latih:", X_train.shape, "uji:", X_test.shape)

# %% [markdown]
# ## 6. Pelatihan Linear Regression dan evaluasi

# %%
model = LinearRegression()
model.fit(X_train, y_train)
pred = model.predict(X_test)

def evaluate(y, p):
    return {"MAE": mean_absolute_error(y, p),
            "RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "R2": r2_score(y, p)}

metrics = {"linear_regression": evaluate(y_test, pred),
           "baseline_lag_1": evaluate(y_test, X_test["lag_1"]),
           "baseline_lag_24": evaluate(y_test, X_test["lag_24"])}
print(pd.DataFrame(metrics).T.round(4))

# %% [markdown]
# ## 7. Visualisasi hasil

# %%
n = 24 * 7
plt.figure(figsize=(11, 3.5))
plt.plot(y_test.index[:n], y_test.values[:n], label="Aktual")
plt.plot(y_test.index[:n], pred[:n], label="Prediksi")
plt.title("Aktual vs prediksi (7 hari pertama data uji)"); plt.ylabel("kW"); plt.legend()
plt.tight_layout(); plt.savefig("aktual_vs_prediksi.png", dpi=150); plt.show()

plt.figure(figsize=(4.5, 4.5))
plt.scatter(y_test, pred, s=4, alpha=0.4)
lim = [0, max(y_test.max(), pred.max())]
plt.plot(lim, lim, "r--"); plt.xlabel("Aktual (kW)"); plt.ylabel("Prediksi (kW)")
plt.title("Sebaran aktual vs prediksi"); plt.tight_layout()
plt.savefig("scatter.png", dpi=150); plt.show()

coef = pd.Series(model.coef_, index=FEATURES).sort_values()
coef.plot(kind="barh", figsize=(6, 4), title="Koefisien regresi"); plt.tight_layout()
plt.savefig("koefisien.png", dpi=150); plt.show()

# %% [markdown]
# ## 8. Menyimpan model untuk deploy

# %%
os.makedirs("model", exist_ok=True)
joblib.dump({"model": model, "features": FEATURES}, "model/model.pkl")
full.dropna().tail(24 * 8).rename("gap_kw").to_frame().to_csv("model/riwayat_terakhir.csv")
with open("model/metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)
print("tersimpan: model/model.pkl, model/riwayat_terakhir.csv, model/metrics.json")

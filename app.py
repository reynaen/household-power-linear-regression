import json, os
import joblib
import pandas as pd
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)
BASE = os.path.dirname(os.path.abspath(__file__))
bundle = joblib.load(os.path.join(BASE, "model", "model.pkl"))
model, FEATURES = bundle["model"], bundle["features"]
riwayat = pd.read_csv(os.path.join(BASE, "model", "riwayat_terakhir.csv"), index_col=0, parse_dates=True)["gap_kw"]
with open(os.path.join(BASE, "model", "metrics.json")) as f:
    metrics = json.load(f)


def nilai_awal():
    """Nilai bawaan formulir dari data riwayat terakhir untuk jam berikutnya."""
    nxt = riwayat.index[-1] + pd.Timedelta(hours=1)
    h = riwayat
    return {
        "lag_1": round(h.iloc[-1], 3), "lag_2": round(h.iloc[-2], 3), "lag_3": round(h.iloc[-3], 3),
        "lag_24": round(h.iloc[-24], 3), "lag_168": round(h.iloc[-168], 3),
        "roll_24": round(h.iloc[-24:].mean(), 3),
        "hour": nxt.hour, "dayofweek": nxt.dayofweek, "month": nxt.month,
    }


@app.route("/")
def index():
    return render_template(
        "index.html",
        v=nilai_awal(),
        m=metrics["linear_regression"],
        hist=[round(float(x), 3) for x in riwayat.iloc[-48:]],
    )


@app.route("/predict", methods=["POST"])
def predict():
    try:
        d = request.get_json(force=True)
        row = {k: float(d[k]) for k in FEATURES if k != "is_weekend"}
        if not (0 <= row["hour"] <= 23 and 0 <= row["dayofweek"] <= 6 and 1 <= row["month"] <= 12):
            return jsonify(error="jam 0-23, hari 0-6, bulan 1-12"), 400
        row["is_weekend"] = 1.0 if row["dayofweek"] >= 5 else 0.0
        x = pd.DataFrame([row])[FEATURES]
        y = max(float(model.predict(x)[0]), 0.0)
        return jsonify(kw=round(y, 3), kwh_hari=round(y * 24, 2))
    except (KeyError, ValueError, TypeError):
        return jsonify(error="semua kolom harus berupa angka"), 400


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))

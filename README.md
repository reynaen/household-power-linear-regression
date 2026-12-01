# Prediksi Konsumsi Energi Listrik Rumah Tangga Menggunakan Linear Regression

Proyek UTS Pembelajaran Mesin (semester 5). Aplikasi web yang memprediksi daya aktif rata-rata rumah tangga pada jam berikutnya berdasarkan pola pemakaian historis, menggunakan algoritma Linear Regression.

**Aplikasi:** https://household-power-linear-regression-production.up.railway.app/
**Video demo:** https://youtu.be/21Kj6EcxphE

## Dataset

Individual Household Electric Power Consumption (UCI Machine Learning Repository), diambil melalui Kaggle: `uciml/electric-power-consumption-data-set`. Data berupa pengukuran per menit pada satu rumah tangga selama hampir 4 tahun. Variabel target adalah `Global_active_power` (kW).

## Metode

1. Nilai `?` diperlakukan sebagai nilai hilang, lalu data diagregasi menjadi rata-rata per jam.
2. Fitur: lag 1, 2, 3, 24, dan 168 jam, rata-rata bergerak 24 jam, jam, hari, bulan, dan penanda akhir pekan.
3. Data dibagi secara kronologis (80% latih, 20% uji).
4. Model: Linear Regression (scikit-learn), dibandingkan dengan baseline lag 1 jam dan lag 24 jam.
5. Metrik: MAE, RMSE, dan R².

## Hasil

| Model | MAE (kW) | RMSE (kW) | R² |
|---|---|---|---|
| Linear Regression | 0,369 | 0,518 | 0,517 |
| Baseline lag 1 jam | 0,394 | 0,602 | 0,349 |
| Baseline lag 24 jam | 0,533 | 0,787 | −0,113 |

## Struktur proyek

```
.
├── app.py                  # aplikasi Flask
├── train.py                # skrip pelatihan model
├── UTS_ML_Prediksi_Listrik.ipynb   # notebook Google Colab
├── requirements.txt
├── Procfile
├── templates/
│   └── index.html
└── model/                  # dihasilkan oleh train.py / notebook
    ├── model.pkl
    ├── riwayat_terakhir.csv
    └── metrics.json
```

## Cara menjalankan

1. Jalankan notebook `UTS_ML_Prediksi_Listrik.ipynb` di Google Colab, lalu unduh folder `model/` dan letakkan di folder proyek.
2. Pasang dependensi dan jalankan aplikasi:

```bash
pip install -r requirements.txt
python app.py
```

3. Buka `http://127.0.0.1:5000`.

## Deploy

Aplikasi dapat dihosting di Render atau PythonAnywhere. Perintah start: `gunicorn app:app`.

## Penulis

Reyna Noernaila (NIM 301240033), Teknik Informatika, Universitas Bale Bandung

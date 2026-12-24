# Prediksi Kanker Payudara dengan Machine Learning

Mini project end-to-end Machine Learning (CRISP-DM): klasifikasi tumor payudara **ganas (malignant)** atau **jinak (benign)** menggunakan Logistic Regression, SVM, dan Random Forest, lengkap dengan aplikasi web Streamlit.

## Ringkasan

| Aspek | Keterangan |
|---|---|
| Dataset | Breast Cancer Wisconsin (Diagnostic), 569 sampel, 30 fitur (UCI / scikit-learn) |
| Preprocessing | StandardScaler dalam Pipeline (tanpa data leakage) |
| Algoritma | Logistic Regression, SVM, Random Forest |
| Tuning | GridSearchCV + StratifiedKFold 5-fold (metrik F1) |
| Model terbaik | Logistic Regression (C = 0,1) |
| Deployment | Streamlit, model disimpan dengan joblib |

## Hasil

| Model | F1 CV (mean ± std) | Akurasi uji | Recall | AUC |
|---|---|---|---|---|
| **Logistic Regression** | **0,9861 ± 0,0042** | 0,9737 | 0,9861 | 0,9957 |
| SVM | 0,9810 ± 0,0082 | 0,9825 | 0,9861 | 0,9937 |
| Random Forest | 0,9700 ± 0,0146 | 0,9561 | 0,9722 | 0,9932 |

Logistic Regression dipilih karena F1 cross-validation tertinggi, variasi antarlipatan kecil, AUC tertinggi, serta sederhana dan mudah ditafsirkan. Fitur yang paling berpengaruh berkaitan dengan ukuran dan kecekungan kontur sel (worst perimeter, worst area, worst concave points).

## Cara Menjalankan

```bash
pip install -r requirements.txt
python train.py                  
python -m streamlit run app.py
https://ml-breast-cancer-muzacky-proyekml.streamlit.app/
```

## Fitur Aplikasi

- 30 slider fitur (mean, standard error, worst) dengan tombol contoh kasus jinak, ganas, dan reset.
- Hasil prediksi berwarna beserta probabilitas tiap kelas dan grafik fitur yang menyimpang dari rata-rata.
- Tab performa model dan informasi dataset.

## Sumber Data

Wolberg, W. H., Street, W. N., & Mangasarian, O. L. (1995). *Breast Cancer Wisconsin (Diagnostic)*. UCI Machine Learning Repository. https://archive.ics.uci.edu/dataset/17

# BIL518 — Meme Kanseri Sınıflandırması

Karar Ağacı ve Naive Bayes sınıflandırıcılarının UCI Breast Cancer Wisconsin veri seti
üzerinde karşılaştırılması. Birincil metrik: kötücül sınıf için **Recall ≥ 0.95**.

## Kurulum

```bash
pip install -r requirements.txt
```

## Tüm Sonuçları Yeniden Üretme

```bash
python src/run_all.py
```

Bu komut sırayla şunları yapar:
1. Veriyi yükler ve `data/processed/` dizinine kaydeder
2. Her iki modeli eğitir, `models/` dizinine kaydeder
3. Test seti değerlendirmesini çalıştırır, tüm grafikleri `reports/figures/` dizinine yazar

Tahmini süre: ~35 saniye (CPU).

## Proje Yapısı

```
proje/
├── data/processed/          — eğitim/test dizileri (.npy)
├── models/                  — eğitilmiş modeller (.pkl)
├── notebooks/
│   ├── 01_eda.ipynb         — Keşifsel veri analizi
│   ├── 02_preprocessing.ipynb — Ön işleme ve bölme
│   ├── 03_modeling.ipynb    — Model eğitimi ve hiperparametre araması
│   └── 04_evaluation.ipynb  — Test seti değerlendirmesi
├── reports/
│   ├── figures/             — Tüm grafikler (.png)
│   └── final_report.md      — Final rapor (Türkçe)
├── results/
│   ├── cv_summary.csv       — Çapraz doğrulama özeti
│   └── test_metrics.csv     — Test seti metrikleri
├── src/
│   ├── preprocessing.py     — get_splits(), build_pipeline()
│   ├── models.py            — train_decision_tree(), train_naive_bayes()
│   ├── evaluation.py        — Metrik ve grafik fonksiyonları
│   └── run_all.py           — Uçtan uca pipeline yürütücü
├── .gitignore
└── requirements.txt
```

## Temel Bulgular

| Model | CV Recall | Test Recall | Test AUC | FN |
|---|---|---|---|---|
| Karar Ağacı | 0.9579 | 0.9048 | 0.9448 | 4 |
| Naive Bayes | 0.9544 | 0.9048 | **0.9868** | 4 |
| Baseline | 0.6386 | 0.4048 | 0.5565 | 25 |

Eşik optimizasyonuyla (threshold=0.010) Karar Ağacı Recall=0.9524'e ulaşmaktadır.
Naive Bayes, ROC-AUC üstünlüğü nedeniyle klinik kullanım için önerilmektedir.


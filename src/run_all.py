"""
BIL518 Data Mining — Tam Otomatik Pipeline Yürütücü

Kullanım:
    python src/run_all.py

Bu betik şu adımları sırayla çalıştırır:
    1. Veri yükleme ve bölme (data/processed/)
    2. Model eğitimi ve hiperparametre araması (models/)
    3. Test seti değerlendirmesi ve tüm figürler (reports/figures/, results/)
"""

import os
import sys
import time

# src/ dizinini path'e ekle
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC_DIR)

import numpy as np
import joblib

from preprocessing import get_splits, load_splits
from models import train_all
from evaluation import (
    compute_metrics, plot_confusion_matrices, plot_roc_curves,
    plot_threshold_analysis, plot_feature_importance, analyse_false_negatives,
    RESULTS_DIR, FIGURES_DIR, MODELS_DIR, MALIGNANT,
)

import pandas as pd
import matplotlib
matplotlib.use('Agg')   # headless — no display required


def step(msg):
    print(f'\n{"="*60}')
    print(f'  {msg}')
    print(f'{"="*60}')


def run():
    t0 = time.time()

    # ------------------------------------------------------------------
    # Step 1 — Data split
    # ------------------------------------------------------------------
    step('Step 1/3 — Data Acquisition & Split')
    X_train, X_test, y_train, y_test, feature_names, target_names = get_splits(save=True)
    print(f'Train: {X_train.shape}  |  Test: {X_test.shape}')
    mal_train = (y_train == 0).mean() * 100
    mal_test  = (y_test  == 0).mean() * 100
    print(f'Malignant ratio — train: {mal_train:.1f}%  test: {mal_test:.1f}%')

    # ------------------------------------------------------------------
    # Step 2 — Model training & tuning
    # ------------------------------------------------------------------
    step('Step 2/3 — Model Training & Hyperparameter Tuning')
    trained = train_all(X_train, y_train, verbose=True)

    # ------------------------------------------------------------------
    # Step 3 — Evaluation & figure generation
    # ------------------------------------------------------------------
    step('Step 3/3 — Evaluation, Figures & Results')

    dt_pipe = joblib.load(os.path.join(MODELS_DIR, 'decision_tree.pkl'))
    nb_pipe = joblib.load(os.path.join(MODELS_DIR, 'naive_bayes.pkl'))
    bl_pipe = joblib.load(os.path.join(MODELS_DIR, 'baseline.pkl'))

    pipelines = {
        'DecisionTree': dt_pipe,
        'NaiveBayes':   nb_pipe,
        'Baseline':     bl_pipe,
    }

    predictions = {}
    rows = []
    for name, pipe in pipelines.items():
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)
        predictions[name] = (y_pred, y_prob[:, MALIGNANT], y_prob)
        rows.append(compute_metrics(name, y_test, y_pred, y_prob))

    # Save test metrics
    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(os.path.join(RESULTS_DIR, 'test_metrics.csv'), index=False)
    print('Saved -> results/test_metrics.csv')

    # Shared format for plot helpers
    models_dict = {n: (p[0], p[1]) for n, p in predictions.items()}

    # Confusion matrices
    plot_confusion_matrices(models_dict, y_test, save=True)
    print('Saved -> reports/figures/confusion_matrices.png')

    # ROC curves
    plot_roc_curves(models_dict, y_test, save=True)
    print('Saved -> reports/figures/roc_curves.png')

    # Threshold analysis
    plot_threshold_analysis(models_dict, y_test, target_recall=0.95, save=True)
    print('Saved -> reports/figures/threshold_analysis.png')

    # Feature importance
    plot_feature_importance(dt_pipe, nb_pipe, X_train, y_train,
                            feature_names, top_n=10, save=True)
    print('Saved -> reports/figures/feature_importance.png')

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    elapsed = time.time() - t0
    print(f'\n{"="*60}')
    print(f'  Pipeline complete in {elapsed:.1f}s')
    print(f'{"="*60}')
    print('\nFinal test-set results:')
    print(metrics_df[['model','recall','precision','f1','roc_auc','fn']].to_string(index=False))
    print('\nAll artifacts written to:')
    print(f'  models/          — trained model .pkl files')
    print(f'  results/         — cv_summary.csv, test_metrics.csv')
    print(f'  reports/figures/ — all evaluation plots')


if __name__ == '__main__':
    run()

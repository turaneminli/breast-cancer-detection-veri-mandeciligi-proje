"""
BIL518 Data Mining — Task 4: Evaluation, Comparison & Hypothesis Test

Design notes
------------
* In sklearn's breast_cancer dataset the encoding is 0=malignant, 1=benign.
  All per-class recall/precision/F1 metrics here use pos_label=0 so they
  reflect the clinically critical malignant class, matching the hypothesis.
* For ROC-AUC, roc_auc_score is symmetric, so passing y_prob[:,1] (benign
  probability) is equivalent to passing y_prob[:,0] with pos_label=0.
* Threshold analysis sweeps the decision threshold on P(malignant) = y_prob[:,0].
  At threshold T: predict malignant if P(malignant) >= T.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import joblib
from sklearn.metrics import (
    confusion_matrix, classification_report,
    precision_score, recall_score, f1_score, accuracy_score,
    roc_auc_score, roc_curve, precision_recall_curve,
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), '..', 'results')
FIGURES_DIR = os.path.join(os.path.dirname(__file__), '..', 'reports', 'figures')
MODELS_DIR  = os.path.join(os.path.dirname(__file__), '..', 'models')
MALIGNANT   = 0   # sklearn breast_cancer encoding
BENIGN      = 1

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Core metrics
# ---------------------------------------------------------------------------
def compute_metrics(name, y_true, y_pred, y_prob):
    """
    Return a flat dict of all evaluation metrics for one model.

    y_prob : 2-column array [P(malignant), P(benign)] from predict_proba.

    roc_auc_score uses y_prob[:,1] (benign probability) — sklearn's convention
    treats the higher-index class as the positive class, so passing P(benign)
    gives the correct AUC that is symmetric and model-quality comparable.
    AUROC for class-0 == AUROC for class-1 in binary classification.
    """
    cm = confusion_matrix(y_true, y_pred, labels=[MALIGNANT, BENIGN])
    return {
        'model':     name,
        'accuracy':  round(accuracy_score(y_true, y_pred),                       4),
        'recall':    round(recall_score   (y_true, y_pred, pos_label=MALIGNANT),  4),
        'precision': round(precision_score(y_true, y_pred, pos_label=MALIGNANT,
                                          zero_division=0),                       4),
        'f1':        round(f1_score       (y_true, y_pred, pos_label=MALIGNANT),  4),
        'roc_auc':   round(roc_auc_score  (y_true, y_prob[:, BENIGN]),            4),
        'fn':        int(cm[0, 1]),
        'fp':        int(cm[1, 0]),
    }


def threshold_for_recall(y_true, y_prob_malignant, target_recall=0.95):
    """
    Find the lowest threshold on P(malignant) that achieves >= target_recall.
    Returns (threshold, achieved_recall, precision_at_threshold).
    """
    thresholds = np.linspace(0.01, 0.99, 500)
    best_thresh, best_rec, best_prec = 0.5, 0.0, 0.0
    for t in thresholds:
        y_pred_t = (y_prob_malignant >= t).astype(int)
        # map back: 1 in pred → malignant (class 0) if threshold on P(mal)
        y_pred_labels = np.where(y_pred_t == 1, MALIGNANT, BENIGN)
        rec  = recall_score(y_true, y_pred_labels, pos_label=MALIGNANT, zero_division=0)
        prec = precision_score(y_true, y_pred_labels, pos_label=MALIGNANT, zero_division=0)
        if rec >= target_recall:
            best_thresh, best_rec, best_prec = t, rec, prec
            break   # lowest threshold achieving target (scan from low → high)
    return best_thresh, best_rec, best_prec


# ---------------------------------------------------------------------------
# Figure 1 — Confusion Matrices
# ---------------------------------------------------------------------------
def plot_confusion_matrices(models_dict, y_true, save=True):
    """
    Side-by-side annotated confusion matrices (excludes baseline).
    models_dict: {name: (y_pred, y_prob_mal)}
    """
    real_models = {k: v for k, v in models_dict.items() if k != 'Baseline'}
    n = len(real_models)
    fig, axes = plt.subplots(1, n, figsize=(7 * n, 5))
    if n == 1:
        axes = [axes]

    for ax, (name, (y_pred, _)) in zip(axes, real_models.items()):
        cm = confusion_matrix(y_true, y_pred, labels=[MALIGNANT, BENIGN])
        # Labels: rows=actual, cols=predicted
        annot = np.array([
            [f'TP\n{cm[0,0]}', f'FN\n{cm[0,1]}'],
            [f'FP\n{cm[1,0]}', f'TN\n{cm[1,1]}'],
        ])
        sns.heatmap(
            cm, annot=annot, fmt='', cmap='Blues',
            xticklabels=['Pred Malignant', 'Pred Benign'],
            yticklabels=['Actual Malignant', 'Actual Benign'],
            linewidths=1, linecolor='white', ax=ax,
            cbar_kws={'shrink': 0.8},
        )
        recall  = recall_score(y_true, y_pred, pos_label=MALIGNANT)
        precis  = precision_score(y_true, y_pred, pos_label=MALIGNANT, zero_division=0)
        ax.set_title(f'{name}\nRecall={recall:.3f}  Precision={precis:.3f}',
                     fontsize=12, fontweight='bold')

    plt.suptitle('Confusion Matrices — Held-out Test Set (n=114)', fontsize=13, fontweight='bold')
    plt.tight_layout()
    if save:
        fig.savefig(os.path.join(FIGURES_DIR, 'confusion_matrices.png'), dpi=150, bbox_inches='tight')
    return fig


# ---------------------------------------------------------------------------
# Figure 2 — ROC Curves
# ---------------------------------------------------------------------------
def plot_roc_curves(models_dict, y_true, save=True):
    """Overlay ROC curves for all real models on one axis."""
    real_models = {k: v for k, v in models_dict.items() if k != 'Baseline'}
    colors = ['#27ae60', '#2980b9', '#e74c3c', '#8e44ad']

    fig, ax = plt.subplots(figsize=(7, 6))
    for (name, (_, y_prob_mal)), color in zip(real_models.items(), colors):
        fpr, tpr, _ = roc_curve(y_true, y_prob_mal, pos_label=MALIGNANT)
        auc = roc_auc_score(y_true, 1.0 - y_prob_mal)
        ax.plot(fpr, tpr, lw=2, color=color, label=f'{name}  AUC={auc:.4f}')

    ax.plot([0, 1], [0, 1], 'k--', lw=1, label='Random')
    ax.set_xlabel('False Positive Rate (1 - Specificity)', fontsize=11)
    ax.set_ylabel('True Positive Rate (Sensitivity / Recall)', fontsize=11)
    ax.set_title('ROC Curves — Malignant Class (pos_label=0)', fontweight='bold', fontsize=13)
    ax.legend(loc='lower right', fontsize=10)
    ax.set_xlim([-0.01, 1.01])
    ax.set_ylim([-0.01, 1.05])
    plt.tight_layout()
    if save:
        fig.savefig(os.path.join(FIGURES_DIR, 'roc_curves.png'), dpi=150, bbox_inches='tight')
    return fig


# ---------------------------------------------------------------------------
# Figure 3 — Threshold Analysis
# ---------------------------------------------------------------------------
def plot_threshold_analysis(models_dict, y_true, target_recall=0.95, save=True):
    """Precision & Recall vs decision threshold for each real model."""
    real_models = {k: v for k, v in models_dict.items() if k != 'Baseline'}
    n = len(real_models)
    fig, axes = plt.subplots(1, n, figsize=(8 * n, 5), sharey=True)
    if n == 1:
        axes = [axes]

    thresholds = np.linspace(0.01, 0.99, 300)
    results = {}

    for ax, (name, (_, y_prob_mal)) in zip(axes, real_models.items()):
        precs, recs = [], []
        for t in thresholds:
            y_pred_labels = np.where(y_prob_mal >= t, MALIGNANT, BENIGN)
            recs.append(recall_score(y_true, y_pred_labels, pos_label=MALIGNANT, zero_division=0))
            precs.append(precision_score(y_true, y_pred_labels, pos_label=MALIGNANT, zero_division=0))

        ax.plot(thresholds, recs,  lw=2, color='#e74c3c', label='Recall (malignant)')
        ax.plot(thresholds, precs, lw=2, color='#2980b9', label='Precision (malignant)')
        ax.axhline(target_recall, color='#e74c3c', linestyle='--', lw=1.2,
                   label=f'Target Recall={target_recall}')

        # Find threshold achieving target recall
        best_t, best_rec, best_prec = threshold_for_recall(y_true, y_prob_mal, target_recall)
        ax.axvline(best_t, color='grey', linestyle=':', lw=1.5,
                   label=f'Thresh={best_t:.2f}\nRecall={best_rec:.3f}\nPrec={best_prec:.3f}')
        ax.scatter([best_t], [best_rec],  color='#e74c3c', s=80, zorder=5)
        ax.scatter([best_t], [best_prec], color='#2980b9', s=80, zorder=5)

        ax.set_xlabel('Decision Threshold on P(malignant)', fontsize=11)
        ax.set_ylabel('Score', fontsize=11)
        ax.set_title(f'{name}', fontweight='bold', fontsize=12)
        ax.legend(fontsize=9, loc='center left')
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1.05])

        results[name] = {'threshold': best_t, 'recall': best_rec, 'precision': best_prec}

    plt.suptitle(f'Precision & Recall vs Decision Threshold (Target Recall ≥ {target_recall})',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    if save:
        fig.savefig(os.path.join(FIGURES_DIR, 'threshold_analysis.png'), dpi=150, bbox_inches='tight')
    return fig, results


# ---------------------------------------------------------------------------
# Figure 4 — Feature Importance
# ---------------------------------------------------------------------------
def plot_feature_importance(dt_pipeline, nb_pipeline, X_train, y_train,
                             feature_names, top_n=10, save=True):
    """
    Decision Tree: feature_importances_ (Gini/entropy reduction).
    Naive Bayes: standardised mean-difference |mu_mal - mu_ben| / sigma_pooled
                 as a proxy for class-discriminative power.
    """
    dt_clf = dt_pipeline.named_steps['classifier']
    importances = pd.Series(dt_clf.feature_importances_, index=feature_names)
    top_dt = importances.nlargest(top_n)

    # NB proxy importance: scaled class-mean separation
    scaler = dt_pipeline.named_steps['scaler']   # same scaler used for NB too
    X_s    = scaler.transform(X_train)
    df_s   = pd.DataFrame(X_s, columns=feature_names)
    df_s['target'] = y_train
    mal_mean = df_s[df_s['target'] == MALIGNANT].drop('target', axis=1).mean()
    ben_mean = df_s[df_s['target'] == BENIGN   ].drop('target', axis=1).mean()
    pooled_std = df_s.drop('target', axis=1).std()
    nb_importance = (abs(mal_mean - ben_mean) / pooled_std).sort_values(ascending=False)
    top_nb = nb_importance.head(top_n)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Decision Tree
    colors_dt = ['#e74c3c' if i == 0 else '#2ecc71' if i < 3 else '#3498db'
                 for i in range(top_n)]
    axes[0].barh(top_dt.index[::-1], top_dt.values[::-1],
                 color=colors_dt[::-1], edgecolor='white')
    axes[0].set_xlabel('Feature Importance (entropy reduction)', fontsize=11)
    axes[0].set_title(f'Decision Tree — Top {top_n} Features', fontweight='bold', fontsize=12)
    axes[0].tick_params(axis='y', labelsize=9)
    for i, (val, name) in enumerate(zip(top_dt.values[::-1], top_dt.index[::-1])):
        axes[0].text(val + 0.001, i, f'{val:.4f}', va='center', fontsize=8)

    # Naive Bayes
    colors_nb = ['#e74c3c' if i == 0 else '#2ecc71' if i < 3 else '#3498db'
                 for i in range(top_n)]
    axes[1].barh(top_nb.index[::-1], top_nb.values[::-1],
                 color=colors_nb[::-1], edgecolor='white')
    axes[1].set_xlabel('Class-Mean Separation (|Δμ| / σ, standardised space)', fontsize=11)
    axes[1].set_title(f'Naive Bayes — Top {top_n} Features (proxy)', fontweight='bold', fontsize=12)
    axes[1].tick_params(axis='y', labelsize=9)
    for i, (val, name) in enumerate(zip(top_nb.values[::-1], top_nb.index[::-1])):
        axes[1].text(val + 0.005, i, f'{val:.3f}', va='center', fontsize=8)

    plt.suptitle('Feature Importance: Decision Tree vs Naive Bayes', fontsize=13, fontweight='bold')
    plt.tight_layout()
    if save:
        fig.savefig(os.path.join(FIGURES_DIR, 'feature_importance.png'), dpi=150, bbox_inches='tight')
    return fig, top_dt, top_nb


# ---------------------------------------------------------------------------
# Error analysis helper
# ---------------------------------------------------------------------------
def analyse_false_negatives(dt_pipeline, y_true, y_pred, X_test, feature_names, top_n=6):
    """
    Identify False Negatives (missed malignant cases) and inspect which
    features of those cases fall closest to the benign distribution.
    Returns a DataFrame of FN feature values vs. class means.
    """
    fn_mask = (y_true == MALIGNANT) & (y_pred == BENIGN)
    fn_idx  = np.where(fn_mask)[0]

    scaler  = dt_pipeline.named_steps['scaler']
    X_s     = scaler.transform(X_test)
    df_s    = pd.DataFrame(X_s, columns=feature_names)

    # Class means in scaled space
    df_train_s = pd.DataFrame(scaler.transform(X_test), columns=feature_names)
    mal_mask   = y_true == MALIGNANT
    ben_mask   = y_true == BENIGN
    mal_mean   = df_s[mal_mask].mean()
    ben_mean   = df_s[ben_mask].mean()

    if len(fn_idx) == 0:
        return pd.DataFrame(), fn_idx

    fn_rows   = df_s.iloc[fn_idx]
    fn_mean   = fn_rows.mean()

    # Distance of FN mean from benign mean (smaller = closer to benign)
    dist_to_benign = abs(fn_mean - ben_mean)
    closest_to_benign = dist_to_benign.nsmallest(top_n).index.tolist()

    summary = pd.DataFrame({
        'feature':       closest_to_benign,
        'fn_mean':       fn_mean[closest_to_benign].round(3).values,
        'benign_mean':   ben_mean[closest_to_benign].round(3).values,
        'malignant_mean':mal_mean[closest_to_benign].round(3).values,
        'dist_to_benign':dist_to_benign[closest_to_benign].round(3).values,
    })
    return summary, fn_idx


if __name__ == '__main__':
    from preprocessing import load_splits
    X_train, X_test, y_train, y_test, feature_names, target_names = load_splits()

    dt_pipe = joblib.load(os.path.join(MODELS_DIR, 'decision_tree.pkl'))
    nb_pipe = joblib.load(os.path.join(MODELS_DIR, 'naive_bayes.pkl'))

    for name, pipe in [('DecisionTree', dt_pipe), ('NaiveBayes', nb_pipe)]:
        y_pred  = pipe.predict(X_test)
        y_prob  = pipe.predict_proba(X_test)
        m = compute_metrics(name, y_test, y_pred, y_prob)
        print(f'{name}: recall={m["recall"]}  precision={m["precision"]}  '
              f'f1={m["f1"]}  auc={m["roc_auc"]}  FN={m["fn"]}')

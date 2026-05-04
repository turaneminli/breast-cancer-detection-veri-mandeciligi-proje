"""
BIL518 Data Mining — Task 3: Model Development & Hyperparameter Tuning

Design rationale
----------------
* All estimators are wrapped in the Pipeline from preprocessing.py so that
  StandardScaler is refit inside every CV fold — no leakage.
* GridSearchCV is configured with scoring='recall' throughout because the
  project hypothesis targets malignant Recall ≥ 0.95.  Optimising for
  accuracy would sacrifice sensitivity for specificity, which is clinically
  unacceptable in a screening context.
* StratifiedKFold (n_splits=5) preserves the ~37/63 class ratio in every
  fold, preventing an accidentally balanced validation fold from inflating
  reported recall.
* The Decision Tree grid covers both shallow (depth=3) and unconstrained
  (depth=None) trees together with leaf/split constraints so the search
  space spans the full overfitting/underfitting trade-off.
* var_smoothing in GaussianNB acts as a Laplace-style regulariser on feature
  variances.  A log-spaced search reveals whether the default (1e-9) is
  already near-optimal or whether tighter smoothing helps.
"""

import os
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.dummy import DummyClassifier
from sklearn.metrics import make_scorer, recall_score, f1_score, roc_auc_score

from preprocessing import build_pipeline, load_splits

MODELS_DIR  = os.path.join(os.path.dirname(__file__), '..', 'models')
RESULTS_DIR = os.path.join(os.path.dirname(__file__), '..', 'results')
RANDOM_STATE = 42
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

os.makedirs(MODELS_DIR,  exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Shared scoring dict used in cross_validate calls
# ---------------------------------------------------------------------------
SCORING = {
    'recall':   make_scorer(recall_score),
    'f1':       make_scorer(f1_score),
    'roc_auc':  'roc_auc',
}


def _cv_row(model_name, best_params, cv_results):
    """Build a single summary row dict from cross_validate output."""
    return {
        'model':          model_name,
        'params':         str(best_params),
        'cv_recall_mean': round(cv_results['test_recall'].mean(),  4),
        'cv_recall_std':  round(cv_results['test_recall'].std(),   4),
        'cv_f1_mean':     round(cv_results['test_f1'].mean(),      4),
        'cv_auc_mean':    round(cv_results['test_roc_auc'].mean(), 4),
    }


# ---------------------------------------------------------------------------
# Decision Tree
# ---------------------------------------------------------------------------
def train_decision_tree(X_train, y_train, verbose=True):
    """
    Grid-search a Decision Tree (criterion='entropy') optimised for Recall.

    Search space
    ~~~~~~~~~~~~
    max_depth          : [3, 5, 7, 10, None]
    min_samples_split  : [2, 5, 10]
    min_samples_leaf   : [1, 3, 5]
    → 45 candidate configurations × 5 folds = 225 fits

    Returns
    -------
    best_pipeline : fitted Pipeline(scaler, best DecisionTreeClassifier)
    gs            : GridSearchCV object (full results accessible via .cv_results_)
    row           : dict suitable for appending to cv_summary.csv
    """
    param_grid = {
        'classifier__max_depth':         [3, 5, 7, 10, None],
        'classifier__min_samples_split':  [2, 5, 10],
        'classifier__min_samples_leaf':   [1, 3, 5],
    }

    pipe = build_pipeline(
        DecisionTreeClassifier(criterion='entropy', random_state=RANDOM_STATE)
    )

    gs = GridSearchCV(
        pipe, param_grid,
        cv=CV,
        scoring='recall',
        refit=True,
        n_jobs=-1,
        return_train_score=True,
    )
    gs.fit(X_train, y_train)

    best_pipeline = gs.best_estimator_

    # Re-run cross_validate with the full scoring dict on the best pipeline
    cv_results = cross_validate(
        best_pipeline, X_train, y_train,
        cv=CV, scoring=SCORING, return_train_score=False,
    )

    row = _cv_row('DecisionTree', gs.best_params_, cv_results)

    if verbose:
        print(f'\n=== Decision Tree ===')
        print(f'Best params  : {gs.best_params_}')
        print(f'CV recall    : {row["cv_recall_mean"]:.4f} ± {row["cv_recall_std"]:.4f}')
        print(f'CV F1        : {row["cv_f1_mean"]:.4f}')
        print(f'CV AUC       : {row["cv_auc_mean"]:.4f}')
        print(f'Train recall : {gs.cv_results_["mean_train_score"].max():.4f}  '
              f'(CV gap: {gs.cv_results_["mean_train_score"].max() - gs.best_score_:.4f})')

    joblib.dump(best_pipeline, os.path.join(MODELS_DIR, 'decision_tree.pkl'))
    return best_pipeline, gs, row


# ---------------------------------------------------------------------------
# Naive Bayes
# ---------------------------------------------------------------------------
def train_naive_bayes(X_train, y_train, verbose=True):
    """
    Grid-search GaussianNB over var_smoothing, optimised for Recall.

    var_smoothing acts as a regulariser: it adds a fraction of the largest
    per-feature variance to every feature's estimated variance, preventing
    zero-variance numerical collapse and smoothing the posterior.

    Search space
    ~~~~~~~~~~~~
    var_smoothing : log-spaced [1e-12, …, 1e-6] (7 values)
    → 7 configurations × 5 folds = 35 fits

    Returns
    -------
    best_pipeline : fitted Pipeline(scaler, best GaussianNB)
    gs            : GridSearchCV object
    row           : dict suitable for appending to cv_summary.csv
    """
    param_grid = {
        'classifier__var_smoothing': np.logspace(-12, -6, 7),
    }

    pipe = build_pipeline(GaussianNB())

    gs = GridSearchCV(
        pipe, param_grid,
        cv=CV,
        scoring='recall',
        refit=True,
        n_jobs=-1,
        return_train_score=True,
    )
    gs.fit(X_train, y_train)

    best_pipeline = gs.best_estimator_

    cv_results = cross_validate(
        best_pipeline, X_train, y_train,
        cv=CV, scoring=SCORING, return_train_score=False,
    )

    row = _cv_row('NaiveBayes', gs.best_params_, cv_results)

    if verbose:
        print(f'\n=== Naive Bayes ===')
        print(f'Best params  : {gs.best_params_}')
        print(f'CV recall    : {row["cv_recall_mean"]:.4f} ± {row["cv_recall_std"]:.4f}')
        print(f'CV F1        : {row["cv_f1_mean"]:.4f}')
        print(f'CV AUC       : {row["cv_auc_mean"]:.4f}')

    joblib.dump(best_pipeline, os.path.join(MODELS_DIR, 'naive_bayes.pkl'))
    return best_pipeline, gs, row


# ---------------------------------------------------------------------------
# Baseline
# ---------------------------------------------------------------------------
def train_baseline(X_train, y_train, verbose=True):
    """
    Fit a stratified DummyClassifier as the random-chance floor.

    DummyClassifier(strategy='stratified') samples predictions from the
    training class distribution.  Any real model that fails to beat this
    baseline has learned nothing.

    Returns
    -------
    pipeline : fitted Pipeline(scaler, DummyClassifier)
    row      : dict suitable for appending to cv_summary.csv
    """
    pipe = build_pipeline(DummyClassifier(strategy='stratified', random_state=RANDOM_STATE))
    pipe.fit(X_train, y_train)

    cv_results = cross_validate(
        pipe, X_train, y_train,
        cv=CV, scoring=SCORING, return_train_score=False,
    )

    row = _cv_row('Baseline(stratified)', {'strategy': 'stratified'}, cv_results)

    if verbose:
        print(f'\n=== Baseline (stratified dummy) ===')
        print(f'CV recall    : {row["cv_recall_mean"]:.4f} ± {row["cv_recall_std"]:.4f}')
        print(f'CV F1        : {row["cv_f1_mean"]:.4f}')
        print(f'CV AUC       : {row["cv_auc_mean"]:.4f}')

    joblib.dump(pipe, os.path.join(MODELS_DIR, 'baseline.pkl'))
    return pipe, row


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------
def train_all(X_train, y_train, verbose=True):
    """Train all three models, save to disk, write cv_summary.csv."""
    dt_pipe,  dt_gs,  dt_row  = train_decision_tree(X_train, y_train, verbose)
    nb_pipe,  nb_gs,  nb_row  = train_naive_bayes(X_train, y_train, verbose)
    bl_pipe,  bl_row           = train_baseline(X_train, y_train, verbose)

    summary = pd.DataFrame([dt_row, nb_row, bl_row])
    summary.to_csv(os.path.join(RESULTS_DIR, 'cv_summary.csv'), index=False)
    if verbose:
        print(f'\nCV summary saved -> results/cv_summary.csv')

    return {
        'DecisionTree': (dt_pipe, dt_gs),
        'NaiveBayes':   (nb_pipe, nb_gs),
        'Baseline':     (bl_pipe, None),
    }


if __name__ == '__main__':
    X_train, X_test, y_train, y_test, _, _ = load_splits()
    train_all(X_train, y_train, verbose=True)

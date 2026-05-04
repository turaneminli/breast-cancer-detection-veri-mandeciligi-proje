"""
BIL518 Data Mining — Task 2: Preprocessing Pipeline & Train/Test Split

Design rationale
----------------
* StandardScaler is the sole transform step.  Features like `area_worst`
  span 185–4254 while `smoothness_mean` spans 0.05–0.16.  Without scaling,
  the tree's entropy split search and NB's variance estimates are both
  distorted by raw magnitude — scaling puts every feature on equal footing.
* The scaler is wrapped inside a Pipeline so that fit() is called only on
  training data (or each CV fold).  Fitting on the full dataset before
  splitting would constitute data leakage.
* Stratified split preserves the ~37/63 malignant/benign ratio in both folds,
  preventing an accidentally unbalanced test set from distorting Recall.
"""

import os
import numpy as np
import joblib
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

PROCESSED_DIR = os.path.join(os.path.dirname(__file__), '..', 'data', 'processed')
RANDOM_STATE = 42
TEST_SIZE = 0.2


def get_splits(save: bool = True):
    """
    Load the UCI Breast Cancer dataset and return a stratified 80/20 split.

    Returns
    -------
    X_train, X_test, y_train, y_test : np.ndarray
        Raw (unscaled) arrays.  Scaling must happen inside a Pipeline so
        that CV folds each see a freshly fitted scaler.
    feature_names : list[str]
    target_names  : list[str]
    """
    data = load_breast_cancer()
    X, y = data.data, data.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    if save:
        os.makedirs(PROCESSED_DIR, exist_ok=True)
        np.save(os.path.join(PROCESSED_DIR, 'X_train.npy'), X_train)
        np.save(os.path.join(PROCESSED_DIR, 'X_test.npy'),  X_test)
        np.save(os.path.join(PROCESSED_DIR, 'y_train.npy'), y_train)
        np.save(os.path.join(PROCESSED_DIR, 'y_test.npy'),  y_test)
        np.save(os.path.join(PROCESSED_DIR, 'feature_names.npy'), data.feature_names)
        np.save(os.path.join(PROCESSED_DIR, 'target_names.npy'),  data.target_names)

    return X_train, X_test, y_train, y_test, data.feature_names, data.target_names


def load_splits():
    """Load previously saved split arrays from data/processed/."""
    X_train       = np.load(os.path.join(PROCESSED_DIR, 'X_train.npy'))
    X_test        = np.load(os.path.join(PROCESSED_DIR, 'X_test.npy'))
    y_train       = np.load(os.path.join(PROCESSED_DIR, 'y_train.npy'))
    y_test        = np.load(os.path.join(PROCESSED_DIR, 'y_test.npy'))
    feature_names = np.load(os.path.join(PROCESSED_DIR, 'feature_names.npy'), allow_pickle=True)
    target_names  = np.load(os.path.join(PROCESSED_DIR, 'target_names.npy'),  allow_pickle=True)
    return X_train, X_test, y_train, y_test, feature_names, target_names


def build_pipeline(estimator=None):
    """
    Return a Pipeline with StandardScaler as step 0.

    Parameters
    ----------
    estimator : sklearn estimator or None
        If provided, appended as the final 'classifier' step.
        Pass None to get a transform-only pipeline (for EDA / inspection).

    Usage
    -----
    # Inside GridSearchCV — scaler is refit per fold automatically:
    pipe = build_pipeline(DecisionTreeClassifier())
    GridSearchCV(pipe, {'classifier__max_depth': [3, 5, 7]}, ...)

    # Inspect scaled data without a classifier:
    pipe = build_pipeline()
    X_train_s = pipe.fit_transform(X_train)
    """
    steps = [('scaler', StandardScaler())]
    if estimator is not None:
        steps.append(('classifier', estimator))
    return Pipeline(steps)


def build_pca_pipeline(estimator=None, n_components=0.95):
    """
    Variant pipeline: StandardScaler → PCA (retains ≥95 % variance by default).

    Intended for the optional ablation study in Task 4.
    The PCA step is fitted inside CV folds just like the scaler.
    """
    steps = [
        ('scaler', StandardScaler()),
        ('pca',    PCA(n_components=n_components, random_state=RANDOM_STATE)),
    ]
    if estimator is not None:
        steps.append(('classifier', estimator))
    return Pipeline(steps)


if __name__ == '__main__':
    X_train, X_test, y_train, y_test, feature_names, target_names = get_splits(save=True)
    print(f'Train: {X_train.shape}  |  Test: {X_test.shape}')
    for split_name, y_split in [('Train', y_train), ('Test', y_test)]:
        n_mal = (y_split == 0).sum()
        n_ben = (y_split == 1).sum()
        total = len(y_split)
        print(f'  {split_name}  malignant={n_mal} ({n_mal/total*100:.1f}%)  '
              f'benign={n_ben} ({n_ben/total*100:.1f}%)')
    print('Splits saved to data/processed/')

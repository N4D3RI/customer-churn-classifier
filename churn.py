"""Beta Bank churn prediction pipeline.

Every step of the submitted Sprint 9 analysis, written as functions that can be
imported and tested rather than as notebook cells. run_analysis.py drives these
to regenerate every table and figure in the README.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils import shuffle

RANDOM_STATE = 12345

# The configuration the submitted notebook selected out of the 90 point grid.
# It is pinned here rather than re-derived, because the top of that grid is a
# coin flip: several configurations sit within 0.001 F1 of each other on a
# 2,000 row validation set. See section 7 of results/RESULTS.md.
SUBMITTED_CONFIG = {
    "strategy": "class_weight",
    "n_estimators": 200,
    "max_depth": 10,
    "min_samples_leaf": 8,
}

RAW_COLUMNS = [
    "RowNumber",
    "CustomerId",
    "Surname",
    "CreditScore",
    "Geography",
    "Gender",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
    "Exited",
]

IDENTIFIER_COLUMNS = ["RowNumber", "CustomerId", "Surname"]
CATEGORICAL_COLUMNS = ["Geography", "Gender"]
NUMERIC_COLUMNS = [
    "CreditScore",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "EstimatedSalary",
]
TARGET = "Exited"


# ---------------------------------------------------------------- data loading


def load_data(path):
    """Read Churn.csv and refuse to continue if its shape is not what we expect.

    Tenure is the one column allowed to be incomplete. Anything else missing, a
    column gone, or a target that is not strictly 0/1 means the file is not the
    dataset this pipeline was written against, and failing here is cheaper than
    letting bad numbers travel downstream.
    """
    frame = pd.read_csv(path)

    missing_columns = [c for c in RAW_COLUMNS if c not in frame.columns]
    if missing_columns:
        raise ValueError(f"missing expected columns: {missing_columns}")

    unexpected_gaps = frame.drop(columns=["Tenure"]).isna().sum()
    offenders = unexpected_gaps[unexpected_gaps > 0]
    if not offenders.empty:
        raise ValueError(f"unexpected missing values in {list(offenders.index)}")

    target_values = set(frame[TARGET].unique())
    if not target_values <= {0, 1}:
        raise ValueError(f"target must be 0/1, found {sorted(target_values)}")

    return frame


def prepare(frame):
    """Impute Tenure, drop identifiers, one hot encode, return features and target.

    Tenure is missing for 909 of 10,000 rows. The churn rate is 20.4% among rows
    that have it and 20.1% among rows that do not, and the gap is just as flat
    across countries, so the absence carries no signal and the median is a safe
    fill. drop_first=True on the dummies avoids the redundant column that would
    otherwise be perfectly predictable from its siblings.
    """
    data = frame.copy()
    data["Tenure"] = data["Tenure"].fillna(data["Tenure"].median())
    data = data.drop(columns=[c for c in IDENTIFIER_COLUMNS if c in data.columns])
    data = pd.get_dummies(data, columns=CATEGORICAL_COLUMNS, drop_first=True)

    features = data.drop(columns=[TARGET])
    target = data[TARGET]
    return features, target


def split_data(features, target, random_state=RANDOM_STATE):
    """60/20/20 split, stratified twice so the 4:1 class ratio survives into all three."""
    features_train, features_temp, target_train, target_temp = train_test_split(
        features,
        target,
        test_size=0.4,
        random_state=random_state,
        stratify=target,
    )
    features_valid, features_test, target_valid, target_test = train_test_split(
        features_temp,
        target_temp,
        test_size=0.5,
        random_state=random_state,
        stratify=target_temp,
    )
    return (
        features_train,
        features_valid,
        features_test,
        target_train,
        target_valid,
        target_test,
    )


def scale_numeric(features_train, features_valid, features_test):
    """Standardise the continuous columns with a scaler fitted on training rows only."""
    scaler = StandardScaler()
    scaler.fit(features_train[NUMERIC_COLUMNS])

    scaled = []
    for frame in (features_train, features_valid, features_test):
        copy = frame.copy()
        copy[NUMERIC_COLUMNS] = scaler.transform(copy[NUMERIC_COLUMNS])
        scaled.append(copy)

    return (*scaled, scaler)


# ------------------------------------------------------- imbalance corrections


def upsample(features, target, repeat, random_state=RANDOM_STATE):
    """Repeat the minority rows `repeat` times, then shuffle the result."""
    if repeat < 1:
        raise ValueError("repeat must be at least 1")

    features_zeros = features[target == 0]
    features_ones = features[target == 1]
    target_zeros = target[target == 0]
    target_ones = target[target == 1]

    features_upsampled = pd.concat([features_zeros] + [features_ones] * repeat)
    target_upsampled = pd.concat([target_zeros] + [target_ones] * repeat)

    return shuffle(features_upsampled, target_upsampled, random_state=random_state)


def downsample(features, target, fraction, random_state=RANDOM_STATE):
    """Keep `fraction` of the majority rows and all of the minority ones."""
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")

    features_zeros = features[target == 0]
    features_ones = features[target == 1]
    target_zeros = target[target == 0]
    target_ones = target[target == 1]

    features_downsampled = pd.concat(
        [features_zeros.sample(frac=fraction, random_state=random_state), features_ones]
    )
    target_downsampled = pd.concat(
        [target_zeros.sample(frac=fraction, random_state=random_state), target_ones]
    )

    return shuffle(features_downsampled, target_downsampled, random_state=random_state)


# ------------------------------------------------------------------ evaluation


def evaluate(model, features, target):
    """Score a fitted model. AUC comes back as NaN rather than wrong when the
    model cannot produce probabilities."""
    predictions = model.predict(features)

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(features)[:, 1]
        auc = roc_auc_score(target, probabilities)
    else:
        auc = float("nan")

    return {
        "f1": f1_score(target, predictions),
        "auc_roc": auc,
        "precision": precision_score(target, predictions, zero_division=0),
        "recall": recall_score(target, predictions),
        "accuracy": accuracy_score(target, predictions),
        "predicted_positives": int(predictions.sum()),
    }


def confusion(model, features, target):
    """Confusion matrix as a labelled frame, so the rows cannot be read backwards."""
    matrix = confusion_matrix(target, model.predict(features))
    return pd.DataFrame(
        matrix,
        index=["actually stayed", "actually left"],
        columns=["predicted stay", "predicted leave"],
    )


def baseline_models(random_state=RANDOM_STATE):
    """The three untouched algorithms, before any imbalance correction."""
    return {
        "Logistic regression": LogisticRegression(
            random_state=random_state, solver="liblinear"
        ),
        "Decision tree": DecisionTreeClassifier(random_state=random_state),
        "Random forest": RandomForestClassifier(
            random_state=random_state, n_estimators=100
        ),
    }


def weighted_models(random_state=RANDOM_STATE):
    """The same three with class_weight='balanced'."""
    return {
        "Logistic regression (weighted)": LogisticRegression(
            random_state=random_state, solver="liblinear", class_weight="balanced"
        ),
        "Decision tree (weighted)": DecisionTreeClassifier(
            random_state=random_state, class_weight="balanced"
        ),
        "Random forest (weighted)": RandomForestClassifier(
            random_state=random_state, n_estimators=100, class_weight="balanced"
        ),
    }


# --------------------------------------------------------------- model search


def make_forest(n_estimators, max_depth, min_samples_leaf, class_weight=None,
                random_state=RANDOM_STATE, n_jobs=-1):
    return RandomForestClassifier(
        random_state=random_state,
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        class_weight=class_weight,
        n_jobs=n_jobs,
    )


def grid_search(
    training_sets,
    features_valid,
    target_valid,
    n_estimators_grid=(100, 200),
    max_depth_grid=(6, 8, 10, 12, None),
    min_samples_leaf_grid=(1, 4, 8),
    random_state=RANDOM_STATE,
):
    """Search forest hyperparameters jointly with the imbalance strategy.

    training_sets maps a strategy name to (features, target, class_weight). The
    strategy is part of the search rather than something decided beforehand,
    which is what makes the three of them comparable at the end.
    """
    rows = []
    for strategy, (features_fit, target_fit, class_weight) in training_sets.items():
        for n_estimators in n_estimators_grid:
            for max_depth in max_depth_grid:
                for min_samples_leaf in min_samples_leaf_grid:
                    model = make_forest(
                        n_estimators,
                        max_depth,
                        min_samples_leaf,
                        class_weight,
                        random_state,
                    )
                    model.fit(features_fit, target_fit)
                    scores = evaluate(model, features_valid, target_valid)
                    rows.append(
                        {
                            "strategy": strategy,
                            "n_estimators": n_estimators,
                            "max_depth": max_depth,
                            "min_samples_leaf": min_samples_leaf,
                            "f1_valid": round(scores["f1"], 4),
                            "auc_valid": round(scores["auc_roc"], 4),
                        }
                    )

    return (
        pd.DataFrame(rows)
        .sort_values("f1_valid", ascending=False)
        .reset_index(drop=True)
    )


def tune_threshold(probabilities, target, thresholds=None):
    """Sweep the decision threshold and return every score, not just the winner."""
    if thresholds is None:
        thresholds = np.arange(0.20, 0.81, 0.01)

    scores = [
        f1_score(target, (probabilities >= t).astype(int)) for t in thresholds
    ]
    best_index = int(np.argmax(scores))
    return {
        "thresholds": np.asarray(thresholds),
        "scores": np.asarray(scores),
        "best_threshold": float(thresholds[best_index]),
        "best_f1": float(scores[best_index]),
        "f1_at_default": float(f1_score(target, (probabilities >= 0.5).astype(int))),
    }


# ------------------------------------------------- checks the brief did not ask for


def seed_stability(features, target, model_factory, seeds, random_state=RANDOM_STATE):
    """Re-split and refit under several seeds, so one F1 becomes a mean and a spread."""
    scores = []
    for seed in seeds:
        splits = split_data(features, target, random_state=seed)
        f_train, f_valid, f_test, t_train, t_valid, t_test = splits
        f_train, f_valid, f_test, _ = scale_numeric(f_train, f_valid, f_test)

        model = model_factory(seed)
        model.fit(f_train, t_train)
        scores.append(evaluate(model, f_test, t_test))

    frame = pd.DataFrame(scores, index=list(seeds))
    frame.index.name = "seed"
    return frame


def cross_validate_f1(model, features, target, folds=5, random_state=RANDOM_STATE):
    """Stratified k fold F1. 2,000 validation rows cannot separate models a point
    apart, so this replaces a single number with a mean and a standard deviation."""
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_state)
    scores = cross_val_score(model, features, target, cv=splitter, scoring="f1")
    return {"scores": scores, "mean": float(scores.mean()), "std": float(scores.std())}


def majority_baseline_f1(target):
    """F1 of always predicting 'nobody churns'. It is zero, and that is the point:
    the accuracy of that same model is 79.6%."""
    predictions = np.zeros(len(target), dtype=int)
    return {
        "f1": f1_score(target, predictions, zero_division=0),
        "accuracy": accuracy_score(target, predictions),
    }

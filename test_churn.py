"""Tests for the Beta Bank churn pipeline.

They run against a synthetic frame built to match the real dataset's schema,
its 4:1 class balance and its gaps in Tenure, so the suite works without the
course data. Each test checks a claim the README makes rather than just
exercising a line of code.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier

import churn


N_ROWS = 1200


@pytest.fixture(scope="module")
def raw_frame():
    """A stand in for Churn.csv: same columns, same dtypes, ~20% churn, gappy Tenure."""
    rng = np.random.RandomState(0)
    exited = (rng.rand(N_ROWS) < 0.2).astype(int)

    frame = pd.DataFrame(
        {
            "RowNumber": np.arange(1, N_ROWS + 1),
            "CustomerId": rng.randint(15_000_000, 16_000_000, N_ROWS),
            "Surname": [f"Name{i}" for i in range(N_ROWS)],
            "CreditScore": rng.randint(350, 851, N_ROWS),
            "Geography": rng.choice(["France", "Germany", "Spain"], N_ROWS),
            "Gender": rng.choice(["Male", "Female"], N_ROWS),
            # Age carries real signal, so the models have something to find.
            "Age": (rng.randint(18, 70, N_ROWS) + exited * 8).clip(18, 92),
            "Tenure": rng.randint(0, 11, N_ROWS).astype(float),
            "Balance": rng.rand(N_ROWS) * 250_000,
            "NumOfProducts": rng.randint(1, 5, N_ROWS),
            "HasCrCard": rng.randint(0, 2, N_ROWS),
            "IsActiveMember": rng.randint(0, 2, N_ROWS),
            "EstimatedSalary": rng.rand(N_ROWS) * 200_000,
            "Exited": exited,
        }
    )
    gaps = rng.choice(N_ROWS, size=int(N_ROWS * 0.09), replace=False)
    frame.loc[gaps, "Tenure"] = np.nan
    return frame


@pytest.fixture(scope="module")
def csv_path(tmp_path_factory, raw_frame):
    path = tmp_path_factory.mktemp("data") / "Churn.csv"
    raw_frame.to_csv(path, index=False)
    return path


@pytest.fixture(scope="module")
def prepared(raw_frame):
    return churn.prepare(raw_frame)


@pytest.fixture(scope="module")
def splits(prepared):
    features, target = prepared
    return churn.split_data(features, target)


# ------------------------------------------------------------------- loading


def test_load_data_accepts_a_well_formed_file(csv_path):
    frame = churn.load_data(csv_path)
    assert len(frame) == N_ROWS
    assert list(frame.columns) == churn.RAW_COLUMNS


def test_load_data_rejects_a_missing_column(tmp_path, raw_frame):
    path = tmp_path / "no_age.csv"
    raw_frame.drop(columns=["Age"]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="missing expected columns"):
        churn.load_data(path)


def test_load_data_rejects_gaps_outside_tenure(tmp_path, raw_frame):
    broken = raw_frame.copy()
    broken.loc[0, "Balance"] = np.nan
    path = tmp_path / "gappy.csv"
    broken.to_csv(path, index=False)
    with pytest.raises(ValueError, match="unexpected missing values"):
        churn.load_data(path)


def test_load_data_rejects_a_non_binary_target(tmp_path, raw_frame):
    broken = raw_frame.copy()
    broken.loc[0, "Exited"] = 2
    path = tmp_path / "bad_target.csv"
    broken.to_csv(path, index=False)
    with pytest.raises(ValueError, match="target must be 0/1"):
        churn.load_data(path)


# --------------------------------------------------------------- preparation


def test_prepare_fills_tenure_with_the_median(raw_frame, prepared):
    features, _ = prepared
    assert features.isna().sum().sum() == 0
    filled = features.loc[raw_frame["Tenure"].isna(), "Tenure"]
    assert (filled == raw_frame["Tenure"].median()).all()


def test_prepare_drops_the_identifier_columns(prepared):
    features, _ = prepared
    for column in churn.IDENTIFIER_COLUMNS:
        assert column not in features.columns


def test_prepare_drops_one_dummy_per_category(prepared):
    """drop_first leaves Germany and Spain but not France, Male but not Female."""
    features, _ = prepared
    assert "Geography_Germany" in features.columns
    assert "Geography_Spain" in features.columns
    assert "Geography_France" not in features.columns
    assert "Gender_Male" in features.columns
    assert "Gender_Female" not in features.columns


def test_prepare_leaves_no_object_columns(prepared):
    features, _ = prepared
    assert not any(features.dtypes == object)


# -------------------------------------------------------------------- splits


def test_split_is_sixty_twenty_twenty(prepared, splits):
    features, _ = prepared
    f_train, f_valid, f_test, *_ = splits
    assert len(f_train) == pytest.approx(len(features) * 0.6, abs=2)
    assert len(f_valid) == pytest.approx(len(features) * 0.2, abs=2)
    assert len(f_test) == pytest.approx(len(features) * 0.2, abs=2)
    assert len(f_train) + len(f_valid) + len(f_test) == len(features)


def test_stratification_holds_in_every_subset(prepared, splits):
    _, target = prepared
    *_, t_train, t_valid, t_test = splits
    for subset in (t_train, t_valid, t_test):
        assert subset.mean() == pytest.approx(target.mean(), abs=0.01)


def test_the_three_subsets_are_disjoint(splits):
    """The leakage check the headline F1 depends on."""
    f_train, f_valid, f_test, *_ = splits
    train, valid, test = (set(f.index) for f in (f_train, f_valid, f_test))
    assert not train & valid
    assert not train & test
    assert not valid & test


def test_a_fixed_seed_reproduces_and_a_new_one_does_not(prepared):
    features, target = prepared
    first = churn.split_data(features, target, random_state=12345)[0]
    same = churn.split_data(features, target, random_state=12345)[0]
    different = churn.split_data(features, target, random_state=7)[0]
    assert list(first.index) == list(same.index)
    assert list(first.index) != list(different.index)


# -------------------------------------------------------------------- scaling


def test_scaler_is_fitted_on_training_rows_only(splits):
    f_train, f_valid, f_test, *_ = splits
    scaled_train, scaled_valid, scaled_test, scaler = churn.scale_numeric(
        f_train, f_valid, f_test
    )
    assert scaled_train[churn.NUMERIC_COLUMNS].mean().abs().max() < 1e-9
    # Validation and test are transformed, not re-centred on themselves.
    assert scaled_valid[churn.NUMERIC_COLUMNS].mean().abs().max() > 1e-9
    assert np.allclose(scaler.mean_, f_train[churn.NUMERIC_COLUMNS].mean().values)
    assert not scaled_test.equals(f_test)


def test_scaling_leaves_the_binary_columns_alone(splits):
    f_train, f_valid, f_test, *_ = splits
    scaled_train, *_ = churn.scale_numeric(f_train, f_valid, f_test)
    assert (scaled_train["IsActiveMember"] == f_train["IsActiveMember"]).all()
    assert (scaled_train["HasCrCard"] == f_train["HasCrCard"]).all()


# ------------------------------------------------------ imbalance corrections


def test_upsampling_balances_the_classes(splits):
    *_, t_train, _, _ = splits
    f_train = splits[0]
    features_up, target_up = churn.upsample(f_train, t_train, 4)
    assert target_up.mean() > 0.45
    assert (target_up == 0).sum() == (t_train == 0).sum()
    assert (target_up == 1).sum() == (t_train == 1).sum() * 4


def test_downsampling_keeps_every_minority_row(splits):
    f_train, _, _, t_train, _, _ = splits
    features_down, target_down = churn.downsample(f_train, t_train, 0.25)
    assert (target_down == 1).sum() == (t_train == 1).sum()
    assert (target_down == 0).sum() == pytest.approx((t_train == 0).sum() * 0.25, rel=0.02)
    assert len(features_down) == len(target_down)


def test_resampling_keeps_features_and_target_aligned(splits):
    f_train, _, _, t_train, _, _ = splits
    features_up, target_up = churn.upsample(f_train, t_train, 3)
    assert list(features_up.index) == list(target_up.index)


def test_resampling_rejects_nonsense_arguments(splits):
    f_train, _, _, t_train, _, _ = splits
    with pytest.raises(ValueError):
        churn.upsample(f_train, t_train, 0)
    with pytest.raises(ValueError):
        churn.downsample(f_train, t_train, 0)
    with pytest.raises(ValueError):
        churn.downsample(f_train, t_train, 1.5)


# ----------------------------------------------------------------- evaluation


def test_metrics_match_a_hand_worked_confusion_matrix():
    """8 true positives, 4 false positives, 2 false negatives.
    Precision 8/12 = 0.667, recall 8/10 = 0.8, F1 = 2PR/(P+R) = 0.727."""

    class Fixed:
        def predict(self, features):
            return np.array([1] * 12 + [0] * 8)

    target = pd.Series([1] * 8 + [0] * 4 + [1] * 2 + [0] * 6)
    scores = churn.evaluate(Fixed(), None, target)
    assert scores["precision"] == pytest.approx(8 / 12)
    assert scores["recall"] == pytest.approx(0.8)
    assert scores["f1"] == pytest.approx(0.7272727, abs=1e-6)
    assert scores["predicted_positives"] == 12


def test_evaluate_returns_nan_auc_without_predict_proba():
    class NoProbabilities:
        def predict(self, features):
            return np.zeros(10, dtype=int)

    scores = churn.evaluate(NoProbabilities(), None, pd.Series([0] * 8 + [1] * 2))
    assert np.isnan(scores["auc_roc"])


def test_confusion_matrix_rows_are_labelled_the_right_way_round(splits):
    f_train, f_valid, _, t_train, t_valid, _ = splits
    model = DummyClassifier(strategy="constant", constant=0).fit(f_train, t_train)
    matrix = churn.confusion(model, f_valid, t_valid)
    assert matrix.loc["actually left", "predicted leave"] == 0
    assert matrix.loc["actually stayed", "predicted stay"] == int((t_valid == 0).sum())


# ------------------------------------------------------------------- baseline


def test_the_majority_baseline_is_accurate_and_useless(prepared):
    """The whole reason this project is scored on F1 and not accuracy."""
    _, target = prepared
    scores = churn.majority_baseline_f1(target)
    assert scores["accuracy"] > 0.75
    assert scores["f1"] == 0.0


# --------------------------------------------------------------- model search


def test_grid_search_covers_every_combination(splits):
    f_train, f_valid, _, t_train, t_valid, _ = splits
    f_train, f_valid, _, _ = churn.scale_numeric(f_train, f_valid, splits[2])
    grid = churn.grid_search(
        {"class_weight": (f_train, t_train, "balanced")},
        f_valid,
        t_valid,
        n_estimators_grid=(10,),
        max_depth_grid=(4, 6),
        min_samples_leaf_grid=(1, 8),
    )
    assert len(grid) == 4
    assert grid["f1_valid"].is_monotonic_decreasing


def test_threshold_sweep_never_scores_below_its_own_optimum():
    rng = np.random.RandomState(1)
    target = pd.Series((rng.rand(500) < 0.2).astype(int))
    probabilities = np.clip(target * 0.4 + rng.rand(500) * 0.5, 0, 1)
    sweep = churn.tune_threshold(probabilities, target)
    assert sweep["best_f1"] >= sweep["f1_at_default"]
    assert sweep["scores"].max() == pytest.approx(sweep["best_f1"])
    assert 0.2 <= sweep["best_threshold"] <= 0.8


def test_parallelism_is_a_speed_setting_not_a_result_setting(splits):
    f_train, f_valid, f_test, t_train, t_valid, _ = splits
    f_train, f_valid, _, _ = churn.scale_numeric(f_train, f_valid, f_test)
    serial = churn.make_forest(50, 6, 4, "balanced", n_jobs=1).fit(f_train, t_train)
    parallel = churn.make_forest(50, 6, 4, "balanced", n_jobs=-1).fit(f_train, t_train)
    assert np.array_equal(serial.predict(f_valid), parallel.predict(f_valid))


def test_class_weighting_unsticks_logistic_regression(splits):
    """The core finding of the project, as a test: untouched logistic regression
    stays quiet under a 4:1 imbalance, and class weighting makes it speak."""
    f_train, f_valid, f_test, t_train, t_valid, _ = splits
    f_train, f_valid, _, _ = churn.scale_numeric(f_train, f_valid, f_test)

    plain = churn.baseline_models()["Logistic regression"].fit(f_train, t_train)
    weighted = churn.weighted_models()["Logistic regression (weighted)"].fit(
        f_train, t_train
    )

    plain_scores = churn.evaluate(plain, f_valid, t_valid)
    weighted_scores = churn.evaluate(weighted, f_valid, t_valid)

    assert weighted_scores["predicted_positives"] > plain_scores["predicted_positives"]
    assert weighted_scores["recall"] > plain_scores["recall"]


def test_cross_validation_returns_one_score_per_fold(splits):
    f_train, f_valid, f_test, t_train, _, _ = splits
    f_train, *_ = churn.scale_numeric(f_train, f_valid, f_test)
    result = churn.cross_validate_f1(
        churn.make_forest(20, 6, 4, "balanced"), f_train, t_train, folds=5
    )
    assert len(result["scores"]) == 5
    assert result["mean"] == pytest.approx(result["scores"].mean())
    assert result["std"] >= 0


def test_seed_stability_reports_one_row_per_seed(prepared):
    features, target = prepared
    frame = churn.seed_stability(
        features,
        target,
        lambda seed: churn.make_forest(20, 6, 4, "balanced", random_state=seed),
        seeds=[1, 2, 3],
    )
    assert list(frame.index) == [1, 2, 3]
    assert {"f1", "auc_roc", "recall"} <= set(frame.columns)

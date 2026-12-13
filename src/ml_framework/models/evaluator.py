
import pandas as pd

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import (
    make_scorer,
    precision_score,
    recall_score,
    f1_score
)


def evaluate_model_cv(
    pipeline,
    X_train,
    y_train,
    config: dict
) -> dict:
    """
    Evaluate a classification pipeline using cross-validation.

    Returns fold-level results and aggregate metrics.
    """

    evaluation_config = config["evaluation"]

    n_splits = evaluation_config.get("n_splits", 5)
    scoring_metrics = evaluation_config.get("scoring", [])
    positive_label = evaluation_config.get("positive_label")

    random_state = config["project"]["random_state"]

    # Configure stratified cross-validation
    cv = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state
    )

    # Define scoring functions
    available_scorers = {
        "accuracy": "accuracy",
        "precision": make_scorer(
            precision_score,
            pos_label=positive_label,
            zero_division=0
        ),
        "recall": make_scorer(
            recall_score,
            pos_label=positive_label,
            zero_division=0
        ),
        "f1": make_scorer(
            f1_score,
            pos_label=positive_label,
            zero_division=0
        ),
        "roc_auc": "roc_auc"
    }

    unsupported_metrics = [
        metric for metric in scoring_metrics
        if metric not in available_scorers
    ]

    if unsupported_metrics:
        raise ValueError(
            f"Unsupported evaluation metrics: {unsupported_metrics}"
        )

    scoring = {
        metric: available_scorers[metric]
        for metric in scoring_metrics
    }

    # Execute cross-validation
    results = cross_validate(
        estimator=pipeline,
        X=X_train,
        y=y_train,
        cv=cv,
        scoring=scoring,
        return_train_score=False,
        n_jobs=-1
    )

    # Extract fold-level metrics
    fold_results = pd.DataFrame({
        metric: results[f"test_{metric}"]
        for metric in scoring_metrics
    })

    fold_results.index = [
        f"Fold {i + 1}" for i in range(n_splits)
    ]

    # Calculate aggregate metrics
    summary = pd.DataFrame({
        "mean": fold_results.mean(),
        "std": fold_results.std()
    })

    return {
        "fold_results": fold_results,
        "summary": summary,
        "fit_time_mean": results["fit_time"].mean(),
        "score_time_mean": results["score_time"].mean()
    }


import pandas as pd


def prepare_features(
    df: pd.DataFrame,
    config: dict
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Separate configured predictors (X) and target (y).

    Returns:
        X: Predictor DataFrame
        y: Target Series
    """

    dataset_config = config["dataset"]

    numerical_features = dataset_config["numerical_features"]
    categorical_features = dataset_config["categorical_features"]
    target = dataset_config["target"]

    features = numerical_features + categorical_features

    X = df.loc[:, features].copy()
    y = df.loc[:, target].copy()

    print(f"Feature preparation complete: X={X.shape}, y={y.shape}")

    return X, y

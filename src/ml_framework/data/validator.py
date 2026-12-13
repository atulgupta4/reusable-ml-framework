
import pandas as pd
from pandas.api.types import is_numeric_dtype


def validate_dataset(
    df: pd.DataFrame,
    config: dict,
    missing_tokens: tuple = ("?",)
) -> dict:
    """
    Validate dataset structure, configured features,
    data types, and missing values.

    Returns a validation report.
    """

    dataset_config = config["dataset"]

    target = dataset_config["target"]
    numerical_features = dataset_config["numerical_features"]
    categorical_features = dataset_config["categorical_features"]

    # 1. Basic dataset checks
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a Pandas DataFrame")

    if df.empty:
        raise ValueError("Dataset is empty")

    if df.columns.duplicated().any():
        duplicates = df.columns[df.columns.duplicated()].tolist()
        raise ValueError(f"Duplicate columns found: {duplicates}")

    # 2. Validate configured columns
    configured_features = numerical_features + categorical_features

    if len(configured_features) != len(set(configured_features)):
        raise ValueError("Duplicate features in configuration")

    if target in configured_features:
        raise ValueError("Target column cannot also be a predictor")

    required_columns = configured_features + [target]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Configured columns missing from dataset: {missing_columns}"
        )

    # 3. Validate numerical feature types
    type_warnings = []

    for column in numerical_features:
        if not is_numeric_dtype(df[column]):
            type_warnings.append(
                f"Expected numerical data in '{column}', "
                f"found {df[column].dtype}"
            )

    # 4. Calculate missing values
    missing_report = {}

    for column in required_columns:

        null_count = int(df[column].isna().sum())

        placeholder_count = int(
            df[column]
            .astype("string")
            .str.strip()
            .isin(missing_tokens)
            .sum()
        )

        total_missing = null_count + placeholder_count

        missing_report[column] = {
            "null_count": null_count,
            "placeholder_count": placeholder_count,
            "total_missing": total_missing,
            "missing_percentage": round(
                total_missing / len(df) * 100, 2
            )
        }

    # 5. Target distribution
    target_distribution = (
        df[target]
        .value_counts(dropna=False)
        .to_dict()
    )

    report = {
        "dataset_shape": df.shape,
        "numerical_feature_count": len(numerical_features),
        "categorical_feature_count": len(categorical_features),
        "target": target,
        "missing_values": missing_report,
        "target_distribution": target_distribution,
        "type_warnings": type_warnings,
        "validation_status": "passed"
    }

    return report

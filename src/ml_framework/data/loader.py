
from pathlib import Path

import pandas as pd
from sklearn.datasets import fetch_openml


def load_dataset(config: dict) -> pd.DataFrame:
    """
    Load a dataset using the source specified in the YAML configuration.

    Supported sources:
        - openml
        - csv

    Returns:
        pd.DataFrame: Dataset containing features and target.
    """

    dataset_config = config["dataset"]
    source = dataset_config["source"].lower()

    if source == "openml":

        name = dataset_config["name"]
        version = dataset_config.get("version")

        print(f"Loading dataset from OpenML: {name}")

        kwargs = {
            "name": name,
            "as_frame": True,
        }

        if version is not None:
            kwargs["version"] = version

        dataset = fetch_openml(**kwargs)

        # OpenML normally provides the complete DataFrame here,
        # including the target column.
        if dataset.frame is not None:
            df = dataset.frame.copy()

        else:
            # Fallback for datasets without a combined frame.
            df = dataset.data.copy()
            target = dataset.target.copy()
            target.name = dataset_config["target"]
            df[target.name] = target

    elif source == "csv":

        csv_path = dataset_config.get("path")

        if not csv_path:
            raise ValueError(
                "CSV source requires 'dataset.path' in configuration"
            )

        path = Path(csv_path)

        if not path.exists():
            raise FileNotFoundError(
                f"CSV file not found: {path.resolve()}"
            )

        print(f"Loading dataset from CSV: {path}")

        df = pd.read_csv(path)

    else:
        raise ValueError(
            f"Unsupported dataset source: {source}. "
            "Supported sources: openml, csv"
        )

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Dataset loader did not return a DataFrame")

    print(f"Dataset loaded successfully: {df.shape}")

    return df

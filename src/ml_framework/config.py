
from pathlib import Path
import yaml


def load_config(config_path: str) -> dict:
    """
    Load and validate the project YAML configuration.
    """

    path = Path(config_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {path}"
        )

    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError("Configuration must be a YAML mapping")

    required_sections = [
        "project",
        "dataset",
        "split"
    ]

    for section in required_sections:
        if section not in config:
            raise ValueError(
                f"Missing configuration section: {section}"
            )

    required_dataset_fields = [
        "source",
        "target",
        "numerical_features",
        "categorical_features"
    ]

    for field in required_dataset_fields:
        if field not in config["dataset"]:
            raise ValueError(
                f"Missing dataset configuration: {field}"
            )

    return config

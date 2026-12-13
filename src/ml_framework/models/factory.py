from sklearn.linear_model import LogisticRegression


def build_model(config: dict):
    """
    Create a machine learning model based on YAML configuration.
    """

    model_config = config["model"]

    model_name = model_config["name"].lower()
    model_params = model_config.get("params", {})

    if model_name == "logistic_regression":
        return LogisticRegression(**model_params)

    raise ValueError(
        f"Unsupported model: {model_name}"
    )
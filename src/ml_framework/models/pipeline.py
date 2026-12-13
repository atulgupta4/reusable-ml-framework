
from sklearn.pipeline import Pipeline

from ml_framework.preprocessing.transformer import build_preprocessor
from ml_framework.models.factory import build_model


def build_pipeline(config: dict) -> Pipeline:
    """
    Build a complete ML pipeline combining preprocessing
    and model training.
    """

    preprocessor = build_preprocessor(config)
    model = build_model(config)

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model)
        ]
    )

    return pipeline

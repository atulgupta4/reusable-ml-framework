
from sklearn.model_selection import train_test_split


def split_dataset(
    X,
    y,
    config: dict
):
    """
    Split features and target into training and test sets.

    Returns:
        X_train, X_test, y_train, y_test
    """

    split_config = config["split"]

    strategy = split_config.get("strategy", "stratified")
    test_size = split_config.get("test_size", 0.20)

    random_state = split_config.get(
        "random_state",
        config["project"]["random_state"]
    )

    if strategy not in ("stratified", "random"):
        raise ValueError(
            f"Unsupported split strategy: {strategy}"
        )

    stratify = y if strategy == "stratified" else None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify
    )

    print("Dataset split completed")
    print(f"Training records: {len(X_train)}")
    print(f"Testing records: {len(X_test)}")

    return X_train, X_test, y_train, y_test


from ml_framework.config import load_config


def main():

    config = load_config(
        "configs/adult_income.yaml"
    )

    print("Project:", config["project"]["name"])
    print("Task:", config["project"]["task"])

    print("Dataset:", config["dataset"]["name"])
    print("Target:", config["dataset"]["target"])

    print(
        "Numerical features:",
        config["dataset"]["numerical_features"]
    )

    print(
        "Categorical features:",
        config["dataset"]["categorical_features"]
    )


if __name__ == "__main__":
    main()

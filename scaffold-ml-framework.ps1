
$root = "reusable-ml-framework"

$folders = @(
    "configs",
    "data/raw",
    "data/processed",
    "notebooks",
    "src/ml_framework/data",
    "artifacts",
    "reports",
    "tests"
)

$files = @(
    "src/ml_framework/__init__.py",
    "src/ml_framework/data/__init__.py",
    "src/ml_framework/config.py",
    "src/ml_framework/data/loader.py",
    "src/ml_framework/data/validator.py",
    "src/ml_framework/data/splitter.py",
    "src/ml_framework/data/preparation.py",
    "notebooks/01_data_exploration.ipynb",
    "configs/adult_income.yaml",
    "requirements.txt",
    "pyproject.toml",
    "run.py"
)

New-Item -ItemType Directory -Path $root -Force | Out-Null

foreach ($folder in $folders) {
    New-Item -ItemType Directory -Path "$root/$folder" -Force | Out-Null
}

foreach ($file in $files) {
    New-Item -ItemType File -Path "$root/$file" -Force | Out-Null
}

Write-Host "Project structure created successfully!"
tree $root /F

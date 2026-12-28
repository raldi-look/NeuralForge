# NeuralForge — Machine Learning Engineering

A reproducible synthetic customer-churn experiment: preprocessing, soft-voting Random Forest and Logistic Regression ensemble, holdout metrics, model serialization, inference and basic feature drift statistics.

## Getting started

Requires Python 3.10+.

```bash
python -m venv .venv
# Activate the virtual environment before installing dependencies.
python -m pip install -r requirements.txt
python neuralforge.py train --out artifacts
python neuralforge.py predict --model artifacts/model.joblib --tenure 12 --monthly 45 --tickets 2 --usage 100
```

## Verification

Run the test suite from the repository root:

```bash
python -m unittest discover -s tests -v
```

## Scope

The generated data and metrics demonstrate an ML workflow; they do not represent real customers or production performance. Only load model files you trust.

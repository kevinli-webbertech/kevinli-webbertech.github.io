# Data Versioning, Experiment Tracking, and Feature Stores

Git is excellent for source code but is generally not suitable for storing large datasets, trained models, and binary artifacts directly. This page covers the core components that fill that gap: data versioning, experiment tracking, the model registry, and feature stores.

## Data versioning with DVC

**DVC (Data Version Control)** allows you to version datasets and associate them with Git commits.

<figure style="margin: 1.25rem 0; max-width: 520px; break-inside: avoid;">
  <img src="../../../images/mlops/dvc-versioning.png" alt="Three Git commits, A, B, and C, each pointing to a dataset version, which in turn points to a model version: Dataset v1 to Model v1, Dataset v2 to Model v2, Dataset v3 to Model v3." width="1130" height="628" style="display: block; max-width: 100%; height: auto;">
  <figcaption>DVC ties each dataset version to a Git commit, and each dataset version to the model it trained.</figcaption>
</figure>

```bash
pip install dvc
git init
dvc init
dvc add data/training.csv
git add .
git commit -m "Training dataset version 1"
pip install "dvc[s3]"
dvc remote add -d storage s3://mlops-datasets
dvc push
git checkout <commit-id>
dvc checkout
```

DVC stores dataset references in Git while large data files can reside in remote storage.

## Experiment tracking with MLflow

MLflow records experiments and makes them comparable.

| Model | Accuracy | F1 score | Run |
|---|---:|---:|---|
| Logistic Regression | 84.2% | 0.831 | 001 |
| Random Forest | 91.5% | 0.904 | 002 |
| XGBoost | 94.3% | 0.936 | 003 |
| Neural Network | 93.1% | 0.925 | 004 |

<figure style="margin: 1.25rem 0; max-width: 620px; break-inside: avoid;">
  <img src="../../../images/mlops/experiment-accuracy.png" alt="Bar chart of illustrative accuracy by model: logistic regression 84.2%, random forest 91.5%, XGBoost 94.3% (highlighted), neural network 93.1%." width="1240" height="710" style="display: block; max-width: 100%; height: auto;">
  <figcaption>Illustrative experiment results comparing four candidate models tracked in MLflow.</figcaption>
</figure>

```bash
pip install mlflow scikit-learn pandas
mlflow server \
  --host 127.0.0.1 \
  --port 5000 \
  --backend-store-uri sqlite:///mlflow.db \
  --default-artifact-root ./artifacts
```

Dashboard: http://localhost:5000

`train.py`

```python
import mlflow
import mlflow.sklearn

from mlflow.models import infer_signature
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("classification-experiment")
X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
params = {"n_estimators": 100, "max_depth": 5, "random_state": 42}
with mlflow.start_run():
    model = RandomForestClassifier(**params)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    f1 = f1_score(y_test, predictions)
    mlflow.log_params(params)
    mlflow.log_metric("accuracy", accuracy)
    mlflow.log_metric("f1_score", f1)
    signature = infer_signature(X_train, model.predict(X_train))
    mlflow.sklearn.log_model(
        model, artifact_path="model", signature=signature,
        input_example=X_train[:2], registered_model_name="ClassificationModel"
    )
    print("Accuracy:", accuracy)
    print("F1 Score:", f1)
```

The dataset is used only as a machine learning demonstration, not as a clinical diagnostic system.

## Model registry

A model registry is similar to a Nexus artifact repository, but specifically designed for machine learning models.

| Version | Accuracy | Status |
|---|---:|---|
| 1 | 88.2% | Archived |
| 2 | 91.5% | Previous release |
| 3 | 94.3% | Champion |
| 4 | 95.1% | Challenger |

```python
from mlflow import MlflowClient
client = MlflowClient(tracking_uri="http://127.0.0.1:5000")
client.set_registered_model_alias(
    name="ClassificationModel", alias="champion", version="3"
)
```

```python
import mlflow.pyfunc
model = mlflow.pyfunc.load_model("models:/ClassificationModel@champion")
```

Rollback can be accomplished by assigning the alias to a previous validated version and reloading the deployed service.

## Feature stores with Feast

| Feature | Example value |
|---|---:|
| RSI 14 | 58.2 |
| MACD | 1.25 |
| EMA 20 | 185.32 |
| EMA 50 | 179.65 |
| ATR 14 | 3.25 |
| ADX | 27.4 |
| Volume ratio | 1.52 |
| 20-day return | 4.8% |

Raw market data flows through feature engineering (RSI, EMA, MACD, ATR) into a Feast feature store, which splits into an offline store of historical features for model training and an online store of the latest features for live inference.

The offline store provides historical features for training, while the online store provides low-latency features for production predictions. A feature store helps prevent training-serving skew. For financial ML applications, point-in-time correctness is critical to preventing look-ahead bias.

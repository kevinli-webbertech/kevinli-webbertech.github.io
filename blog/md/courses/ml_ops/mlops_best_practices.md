# MLOps Best Practices

Practical rules for running ML systems in production. Each section ends with a concrete thing to do.

See also [MLOps Architecture and Diagrams](mlops_architecture.html) and [MLOps Tech Stack](mlops_tech_stack.html).

---

## 1. Version everything

A model can only be reproduced if you can name the exact code, data, parameters and environment that made it.

| Artifact | How to version it |
|---|---|
| Code | Git, with a commit hash recorded in every run |
| Data | DVC or lakeFS, with a data version recorded in every run |
| Parameters | Config files in Git, logged to the experiment tracker |
| Environment | Lock files and a Docker image digest |
| Model | A model registry with numbered versions |

**Do this:** log the Git commit, data version, parameters and image digest on every training run.

---

## 2. Structure the project

A common layout that separates exploration from production code:

```
my-ml-project/
├── data/                 # tracked by DVC, not committed to Git
├── notebooks/            # exploration only
├── src/
│   ├── data/             # loading and validation
│   ├── features/         # feature code shared by training and serving
│   ├── models/           # training and evaluation
│   └── serving/          # API code
├── tests/
│   ├── test_data.py
│   ├── test_features.py
│   └── test_model.py
├── configs/              # parameters, not hard-coded values
├── pipelines/            # orchestration definitions
├── Dockerfile
├── dvc.yaml
└── .github/workflows/
```

**Do this:** move code out of notebooks as soon as it is reused. Notebooks explore; `src/` ships.

---

## 3. Test data, code and models

ML systems need more than unit tests.

| Test type | Example check |
|---|---|
| Data tests | Columns exist, types are right, no unexpected nulls, values in range |
| Feature tests | The same input gives the same features in training and serving |
| Code tests | Unit tests for preprocessing and helper functions |
| Model tests | Accuracy is above a minimum, not worse than the current model, and stable on key slices of the data |
| Integration tests | The container starts, `/health` responds, a sample request returns a valid prediction |
| Load tests | Latency stays under the target at the expected traffic |

A minimal model quality gate that fails the pipeline:

```python
import sys

MIN_ACCURACY = 0.90
MAX_DROP_VS_PRODUCTION = 0.01

def check_gate(candidate_accuracy: float, production_accuracy: float) -> None:
    if candidate_accuracy < MIN_ACCURACY:
        sys.exit(f"Rejected: accuracy {candidate_accuracy:.3f} is below {MIN_ACCURACY}")
    if candidate_accuracy < production_accuracy - MAX_DROP_VS_PRODUCTION:
        sys.exit("Rejected: candidate is worse than the production model")

check_gate(candidate_accuracy=0.93, production_accuracy=0.92)
print("Gate passed")
```

**Do this:** make the pipeline fail automatically when a gate is not met, instead of relying on someone to read a report.

---

## 4. Manage models in a registry

Use a registry so there is one source of truth for which model is live.

- Register every candidate that passes evaluation as a **new version**.
- Attach metrics, the training run and the data version to the version.
- Mark the live version with an **alias** such as `production` and the candidate with `staging`, so deployment code never hard-codes version numbers.
- Keep the previous production version available for fast **rollback**.

```python
import mlflow

client = mlflow.MlflowClient()
client.set_registered_model_alias(name="churn-model", alias="production", version="7")

model = mlflow.pyfunc.load_model("models:/churn-model@production")
```

**Do this:** deploy by alias, and roll back by moving the alias to the previous version.

---

## 5. Deploy gradually

| Strategy | How it works | Use when |
|---|---|---|
| **Shadow** | The new model receives real traffic but its answers are not used; compare against the old model | You want to test with no user risk |
| **Canary** | Send a small share of traffic (for example 5-10%) to the new model, then increase | Most releases |
| **Blue-green** | Run old and new side by side and switch traffic at once | You need instant rollback |
| **A/B test** | Split users to compare business metrics | You must prove business impact |

**Do this:** always define rollback criteria before the release, such as "error rate above 2% or p95 latency above 300 ms."

---

## 6. Monitor three things

| What | Examples | Why |
|---|---|---|
| **System health** | Latency, throughput, error rate, CPU, memory | Keeps the service up |
| **Data quality and drift** | Missing values, new categories, changes in feature distributions | Detects that the inputs have changed |
| **Model quality** | Accuracy, precision and recall once labels arrive, plus business KPIs | Detects that predictions have become worse |

Notes:

- **Data drift** means the inputs changed. **Concept drift** means the relationship between inputs and the right answer changed. A model can fail from either.
- True labels often arrive late (for example, churn is known weeks later). Monitor input drift and prediction distributions in the meantime.
- Alert on trends and thresholds that someone will act on. Too many alerts get ignored.

**Do this:** write down, for each alert, who gets paged and what they should do.

---

## 7. Retrain deliberately

| Trigger | Description |
|---|---|
| **Scheduled** | Retrain on a fixed cadence, such as weekly |
| **Data-driven** | Retrain when enough new labeled data has arrived |
| **Alert-driven** | Retrain when drift or quality alerts fire |

A retrained model goes through the same evaluation gates and gradual rollout as any other change. Do not let automatic retraining push straight to production without gates.

---

## 8. Security and governance

- Never put secrets in Git, notebooks or images. Use a secrets manager or CI secrets.
- Scan dependencies and container images for known vulnerabilities (see [ML Scan Tools and Security Perspective](ml_scan_tools_security.html)).
- Give pipelines the **minimum permissions** they need.
- Keep **lineage**: from any prediction, you should be able to find the model version, training run, code and data.
- Record who approved each production release.
- Check models for bias on important groups before release, and keep documentation (a model card) describing intended use and limits.

---

## 9. Pre-launch checklist

- [ ] Training is reproducible from a single command or pipeline
- [ ] Code, data, parameters and environment are versioned and logged
- [ ] Data, feature, model and integration tests run in CI
- [ ] Quality gates block bad models automatically
- [ ] The model is in a registry with an alias for production
- [ ] Deployment is gradual and a rollback has been tested
- [ ] Dashboards show system health, drift and model quality
- [ ] Alerts have an owner and a runbook
- [ ] Secrets, permissions and dependency scans are in place
- [ ] Someone owns the model after launch

---

## Common mistakes

| Mistake | Fix |
|---|---|
| Training features computed differently than serving features | Share feature code or use a feature store |
| Evaluating only on one overall metric | Also evaluate on important slices of the data |
| No baseline | Always compare to the current production model and a simple heuristic |
| Deploying by version number in code | Deploy by registry alias |
| Monitoring only CPU and latency | Add data drift and model quality |
| Retraining with no gates | Run the same tests and rollout as any release |

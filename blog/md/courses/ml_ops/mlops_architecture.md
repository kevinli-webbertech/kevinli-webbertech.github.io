# MLOps Architecture and Diagrams

This page shows how the pieces of an MLOps system fit together. It builds on [Introduction to MLOps](introduction.html), so read that first if the terms below are new.

---

## 1. The lifecycle at a glance

![MLOps lifecycle](/blog/images/ml_ops/mlops_lifecycle.svg)

Every ML system repeats the same eight stages. What makes it *MLOps* is that the loop closes automatically: monitoring in production feeds back into data collection and training.

| # | Stage | What happens | Output |
|---|---|---|---|
| 1 | Collect data | Pull data from databases, APIs, streams and files | Raw datasets |
| 2 | Validate and prepare | Check schema and quality, clean, and version the data | Versioned, tested dataset |
| 3 | Build features | Compute reusable features | Feature tables (offline and online) |
| 4 | Train and track | Run experiments and record parameters and metrics | Candidate models and run history |
| 5 | Evaluate | Compare against a baseline, check fairness and quality gates | Pass or fail decision |
| 6 | Package and register | Build a container image and register the model version | Registered model and image |
| 7 | Deploy and serve | Roll out with a canary or blue-green strategy | A live endpoint or batch job |
| 8 | Monitor | Track drift, latency, errors and business metrics | Alerts that trigger retraining |

---

## 2. Reference architecture

![MLOps reference architecture](/blog/images/ml_ops/mlops_architecture.svg)

The architecture has five stages from left to right, plus two layers underneath that support all of them.

### Stages

- **Data sources**: operational databases, third-party APIs, event streams, object storage, and labels or feedback collected from users.
- **Data and features**: ingestion jobs, data validation, data versioning, and a feature store so training and serving use the same feature definitions.
- **Train and track**: where data scientists experiment. Every run logs its code version, data version, parameters, metrics and artifacts.
- **Release**: the model registry plus a CI/CD pipeline that tests, builds a container image and deploys it.
- **Serve and monitor**: the running model and the dashboards and alerts around it.

### Supporting layers

- **Orchestration and automation** runs the pipelines on a schedule or on a trigger, such as new data arriving or a drift alert.
- **Platform** is the shared infrastructure: Git, containers, Kubernetes, infrastructure as code, cloud accounts, and identity and secrets management.

---

## 3. Three kinds of pipelines

MLOps combines three pipelines that people often mix up:

| Pipeline | Trigger | What it does | Typical tools |
|---|---|---|---|
| **CI** (continuous integration) | Pull request or commit | Runs unit tests, data tests and linting on code and pipeline definitions | GitHub Actions, Jenkins, GitLab CI |
| **CD** (continuous delivery) | Approved model or merged change | Builds the image, deploys to staging, then production | Argo CD, Helm, GitHub Actions |
| **CT** (continuous training) | Schedule, new data or drift alert | Retrains, evaluates and registers a new model version | Airflow, Kubeflow Pipelines, Prefect |

```
Code commit ──► CI: tests ──► CD: build + deploy ──► Production
                                                       │
New data / drift alert ──► CT: retrain + evaluate ─────┘
                                  │
                                  ▼
                          Model registry (new version)
```

---

## 4. How a model moves to production

1. A data scientist trains a model; the run is logged in the **experiment tracker**.
2. If the run beats the current model on the agreed metrics, it is registered as a **new model version** in the registry.
3. The registry change triggers the **CD pipeline**, which builds a container image.
4. The image is deployed to **staging**, where integration and load tests run.
5. After approval it is released gradually, for example **10% canary, then 50%, then 100%**.
6. **Monitoring** compares live behavior with the training baseline. If quality drops, the alert starts the CT pipeline and the loop begins again.

---

## 5. Maturity levels

| Level | Description | What you automate |
|---|---|---|
| **0: Manual** | Notebooks and scripts run by hand, models copied to servers | Nothing |
| **1: Pipeline automation** | Training is a repeatable pipeline that can be triggered | Data validation, training, evaluation, registration |
| **2: CI/CD automation** | A code change automatically tests, builds and deploys the whole pipeline | Everything in level 1, plus testing and deployment of the pipeline itself |

Move one level at a time. Most teams get the biggest gain from reaching level 1 first: reproducible training and a model registry.

---

## 6. Design questions to answer first

- **How fresh must predictions be?** Batch (daily), near real-time, or streaming. This decides the serving design.
- **How often does the data change?** This sets the retraining schedule and the drift thresholds.
- **What is the cost of a wrong prediction?** Higher cost means stricter evaluation gates and slower rollouts.
- **Who owns the model in production?** Name an owner and an on-call path before launch.
- **What must be auditable?** Keep lineage from prediction back to model version, code and data.

---

## Summary

- The lifecycle is a loop: monitoring feeds retraining.
- Use a **feature store** and a **model registry** to keep training and serving consistent and traceable.
- Keep **CI, CD and CT** as separate pipelines with separate triggers.
- Roll out gradually and measure against a baseline.

Next: [MLOps Tech Stack](mlops_tech_stack.html) and [MLOps Best Practices](mlops_best_practices.html).

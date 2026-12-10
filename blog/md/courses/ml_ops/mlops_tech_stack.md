# MLOps Tech Stack

There is no single MLOps product. A real system is assembled from tools in each layer. This page lists the common choices per layer, then shows three complete stacks you can start from.

For the big picture, see [MLOps Architecture and Diagrams](mlops_architecture.html).

---

## 1. Tools by layer

### Source control and project setup

| Need | Common tools |
|---|---|
| Code versioning | Git, GitHub, GitLab |
| Python environments | venv, conda, Poetry, uv |
| Project templates | Cookiecutter Data Science |

### Data ingestion, quality and versioning

| Need | Common tools |
|---|---|
| Batch processing | Apache Spark, pandas, Polars, dbt |
| Streaming | Apache Kafka, Apache Flink |
| Data validation | Great Expectations, Pandera, Deequ |
| Data versioning | DVC, lakeFS, Delta Lake |
| Storage | Amazon S3, Google Cloud Storage, Azure Blob, MinIO |

### Feature stores

| Tool | Notes |
|---|---|
| Feast | Open source; offline and online stores |
| Tecton | Managed enterprise platform |
| Hopsworks | Open-source core with a managed option |
| SageMaker / Vertex AI Feature Store | Built into the cloud platforms |

### Experiment tracking and model registry

| Tool | Notes |
|---|---|
| MLflow | Open source; tracking, model registry and model packaging |
| Weights & Biases | Hosted experiment tracking and dashboards |
| Neptune | Metadata store for experiments |
| Comet | Experiment tracking and monitoring |

### Training frameworks and tuning

| Need | Common tools |
|---|---|
| Classical ML | scikit-learn, XGBoost, LightGBM |
| Deep learning | PyTorch, TensorFlow, JAX |
| Hyperparameter tuning | Optuna, Ray Tune, Hyperopt |
| Distributed training | Ray, Horovod, PyTorch Distributed, Spark |

### Pipeline orchestration

| Tool | Best for |
|---|---|
| Apache Airflow | General scheduled workflows; very widely used |
| Kubeflow Pipelines | Kubernetes-native ML pipelines |
| Prefect | Python-first workflows with a modern API |
| Dagster | Asset-based pipelines with strong data lineage |
| Argo Workflows | Container-based workflows on Kubernetes |
| ZenML, Metaflow, Flyte | ML-focused frameworks with portable pipelines |

### CI/CD and infrastructure

| Need | Common tools |
|---|---|
| CI | GitHub Actions, Jenkins, GitLab CI |
| CD and GitOps | Argo CD, Flux, Helm |
| Containers | Docker, Podman, container registries |
| Orchestration | Kubernetes |
| Infrastructure as code | Terraform, OpenTofu, Pulumi |
| Secrets | HashiCorp Vault, cloud secret managers |

### Model serving

| Tool | Notes |
|---|---|
| FastAPI | Simple REST wrapper for a model; good starting point |
| BentoML | Package and serve models as containers |
| KServe | Kubernetes-native serving with autoscaling |
| Seldon Core | Kubernetes serving with advanced inference graphs |
| NVIDIA Triton | High-performance multi-framework inference server |
| TorchServe, TensorFlow Serving | Framework-specific servers |
| vLLM | High-throughput serving for large language models |

### Monitoring and observability

| Need | Common tools |
|---|---|
| Infrastructure and service metrics | Prometheus, Grafana, OpenTelemetry |
| Data and model drift | Evidently, WhyLogs, NannyML |
| Logging | OpenSearch / Elasticsearch, Loki |
| Alerting | Alertmanager, PagerDuty, Slack integrations |

---

## 2. Three example stacks

### A. Starter stack (one person or small team)

Goal: reproducible training and a simple deployment with little infrastructure.

| Layer | Choice |
|---|---|
| Code and CI | GitHub and GitHub Actions |
| Data versioning | DVC with an S3 or MinIO remote |
| Tracking and registry | MLflow |
| Orchestration | Prefect or a scheduled GitHub Action |
| Serving | FastAPI in a Docker container |
| Monitoring | Prometheus and Grafana, plus Evidently reports |

### B. Open-source Kubernetes stack

Goal: a platform that scales and avoids vendor lock-in.

| Layer | Choice |
|---|---|
| Code and CI | GitHub and GitHub Actions |
| Data and features | Spark, Great Expectations, lakeFS, Feast |
| Tracking and registry | MLflow |
| Orchestration | Kubeflow Pipelines or Argo Workflows |
| CD | Argo CD and Helm |
| Serving | KServe |
| Monitoring | Prometheus, Grafana, Evidently |
| Infrastructure | Kubernetes managed with Terraform |

### C. Managed cloud stack

Goal: less operations work, at the cost of vendor lock-in.

| Cloud | Main platform | Notable parts |
|---|---|---|
| AWS | Amazon SageMaker | Pipelines, Feature Store, Model Registry, Model Monitor |
| Google Cloud | Vertex AI | Pipelines, Feature Store, Model Registry, Model Monitoring |
| Microsoft Azure | Azure Machine Learning | Pipelines, Model Registry, managed endpoints |
| Multi-cloud | Databricks | Delta Lake, MLflow, Feature Store, Model Serving |

---

## 3. Extra pieces for LLM applications (LLMOps)

Large language model applications keep the same lifecycle but add new layers:

| Need | Common tools |
|---|---|
| Orchestration frameworks | LangChain, LangGraph, LlamaIndex |
| Vector databases | pgvector, Milvus, Weaviate, Qdrant, Pinecone |
| Prompt versioning and tracing | Langfuse, LangSmith, MLflow Tracing |
| Evaluation | Ragas, DeepEval, custom test sets |
| Guardrails | Guardrails AI, NeMo Guardrails |
| Model serving | vLLM, Hugging Face TGI, hosted APIs |

See the course pages on [LangChain and LangGraph](langchain_langgraph.html) and [AutoGen](autogen.html) for hands-on material.

---

## 4. How to choose

1. **Start small.** Pick one tool per layer and replace it only when it hurts.
2. **Prefer open standards** such as containers, MLflow model format and OpenTelemetry. They make switching easier.
3. **Match the team.** A team without Kubernetes experience should not start with Kubeflow.
4. **Count the operations cost.** Managed services save engineering time but cost more per unit and lock you in.
5. **Check the integrations.** The tracker, registry, orchestrator and serving tool must work together.

| If you need... | Consider... |
|---|---|
| Something working this week | Starter stack (A) |
| Many models, many teams | Kubernetes stack (B) or a managed platform (C) |
| Compliance and audit trails | A registry with lineage plus GitOps for deployments |
| LLM or RAG applications | Add the LLMOps layer on top of any stack |

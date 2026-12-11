# MLOps Technology Stack

This page surveys the complete MLOps technology stack by pipeline layer, how it maps onto managed cloud platforms, and a recommended stack for adding MLOps to an existing DevOps environment.

## Complete MLOps technology stack

| Category | Major technologies | Purpose |
|---|---|---|
| Programming | Python, R, SQL | ML development |
| ML frameworks | Scikit-learn, XGBoost, LightGBM | Traditional ML |
| Deep learning | PyTorch, TensorFlow, Keras | Neural networks |
| Data processing | Pandas, Polars, Spark | Data transformation |
| Data streaming | Kafka, Flink | Real-time data |
| Data validation | Great Expectations, Pandera | Data quality |
| Data versioning | DVC, lakeFS | Dataset reproducibility |
| Feature store | Feast, Tecton | Feature management |
| Experiment tracking | MLflow, Weights & Biases | Training metrics |
| Hyperparameter tuning | Optuna, Ray Tune | Model optimization |
| Model registry | MLflow, SageMaker | Model version management |
| Artifact storage | MinIO, Amazon S3 | Model and dataset storage |
| Workflow orchestration | Airflow, Kubeflow, Prefect, Dagster | Automated pipelines |
| Model serving | FastAPI, BentoML, KServe | Inference endpoints |
| GPU inference | NVIDIA Triton, ONNX Runtime | Optimized inference |
| Model monitoring | Evidently, Arize, WhyLabs | Drift and quality |
| Infrastructure monitoring | Prometheus, Grafana | System performance |
| Distributed tracing | OpenTelemetry, Jaeger | Request tracing |
| CI/CD | Jenkins, GitHub Actions, Argo CD | Automated releases |
| Containerization | Docker | Packaging |
| Orchestration | Kubernetes | Scaling and deployment |
| Infrastructure as code | Terraform, Helm | Infrastructure management |

## Cloud MLOps technology stacks

| Component | Self-hosted | AWS | Google Cloud | Azure |
|---|---|---|---|---|
| Data storage | MinIO | S3 | Cloud Storage | Blob Storage |
| Data processing | Spark | Glue / EMR | Dataflow | Azure Databricks |
| ML platform | Kubeflow | SageMaker AI | Vertex AI | Azure Machine Learning |
| Experiment tracking | MLflow | SageMaker | Vertex AI Experiments | MLflow / Azure ML |
| Model registry | MLflow | SageMaker Registry | Vertex AI Registry | Azure ML Registry |
| Feature store | Feast | SageMaker Feature Store | Vertex AI Feature Store | Azure ML Feature Store |
| Kubernetes | Minikube / K8s | EKS | GKE | AKS |
| Monitoring | Prometheus / Grafana | CloudWatch | Cloud Monitoring | Azure Monitor |
| CI/CD | Jenkins | CodePipeline | Cloud Build | Azure DevOps |

Managed cloud platforms reduce infrastructure maintenance, while self-hosted platforms provide greater control and portability.

## Recommended MLOps stack for your development environment

| Technology | Status | Purpose |
|---|---|---|
| Java Spring Boot | Existing | Backend services |
| Python | Existing | ML development |
| GitHub | Existing | Source control |
| Jenkins | Existing | CI/CD |
| Nexus | Existing | Software artifacts |
| Docker | Existing | Containers |
| Kubernetes / Minikube | Existing | Orchestration |
| MySQL | Existing | Relational database |
| MLflow | Add | Model lifecycle |
| DVC | Add | Dataset versioning |
| MinIO | Add | Model artifact storage |
| FastAPI | Add if needed | Model serving |
| Apache Airflow | Add | Pipeline scheduling |
| Feast | Optional initially | Feature store |
| Evidently | Add | Model monitoring |
| Prometheus | Add if needed | Metrics |
| Grafana | Add if needed | Dashboards |
| Kubeflow | Advanced phase | ML orchestration |

The application layer (React/TypeScript or a Spring Boot API gateway) calls a Python FastAPI prediction service, which loads models from the MLflow model registry. Training jobs (PyTorch, XGBoost, or Scikit-learn) write to the same registry, use MySQL or PostgreSQL for metadata, MinIO for artifacts, and Feast or Redis for features. Apache Airflow schedules training, GitHub plus Jenkins plus Nexus handle CI/CD, Docker and Kubernetes run the services, and Evidently, Prometheus, and Grafana monitor everything in production.

"Existing" status reflects previous development work on this stack, not a live inspection of your current environment.

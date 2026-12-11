# MLOps Pipeline Automation

## Orchestration tool comparison

| Feature | Apache Airflow | Kubeflow | MLflow |
|---|---|---|---|
| Primary purpose | Workflow orchestration | Kubernetes-native ML workflows | ML lifecycle management |
| Data pipelines | Excellent | Supported | Limited |
| Training orchestration | Supported | Excellent | Limited |
| Experiment tracking | Limited | Integrations | Excellent |
| Model registry | External | Available components | Excellent |
| Kubernetes required | No | Yes | No |
| Complexity | Medium | High | Low to medium |

Airflow schedules the work, Kubeflow orchestrates Kubernetes-based ML workloads, and MLflow records and manages the models. A typical automated pipeline collects data, validates it, engineers features, trains candidate models, evaluates them, registers the candidate, waits for an approval gate, deploys, and then monitors the result.

## Jenkins CI/CD pipeline

```groovy
pipeline {
    agent any
    stages {
        stage('Checkout') { steps { checkout scm } }
        stage('Install Dependencies') {
            steps { sh 'pip install -r requirements.txt' }
        }
        stage('Validate Data') {
            steps { sh 'python validate_data.py' }
        }
        stage('Unit Tests') { steps { sh 'pytest tests/' } }
        stage('Train Model') { steps { sh 'python train.py' } }
        stage('Evaluate Model') { steps { sh 'python evaluate.py' } }
        stage('Approval') { steps { input 'Approve model deployment?' } }
        stage('Build Image') {
            steps { sh 'docker build -t ml-service:${BUILD_NUMBER} .' }
        }
        stage('Deploy') {
            steps {
                sh '''
                  kubectl set image deployment/ml-prediction \
                    prediction=ml-service:${BUILD_NUMBER}
                  kubectl rollout status deployment/ml-prediction
                '''
            }
        }
    }
}
```

A complete production implementation also requires a container registry, image publishing, credentials, evaluation scripts, model-version promotion, and rollback logic.

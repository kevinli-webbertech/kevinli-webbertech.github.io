# Model Deployment and Serving

Once a model is registered, it needs a way to serve predictions. This page covers a FastAPI inference service, packaging it with Docker, and deploying it to Kubernetes.

## Serving with FastAPI

```bash
pip install fastapi uvicorn mlflow numpy
```

`app.py`

```python
import mlflow
import mlflow.pyfunc
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="ML Prediction Service")
mlflow.set_tracking_uri("http://127.0.0.1:5000")
model = mlflow.pyfunc.load_model("models:/ClassificationModel@champion")

class PredictionRequest(BaseModel):
    features: list[float]

@app.get("/health")
def health():
    return {"status": "UP"}

@app.post("/predict")
def predict(request: PredictionRequest):
    data = np.array([request.features], dtype=np.float64)
    prediction = model.predict(data)
    return {"prediction": int(prediction[0])}
```

```bash
uvicorn app:app --host 0.0.0.0 --port 8080
```

| Endpoint | Method | Purpose |
|---|---|---|
| /health | GET | Health check |
| /predict | POST | Model prediction |
| /docs | GET | Swagger API documentation |
| /openapi.json | GET | OpenAPI specification |

## Docker containerization

```dockerfile
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 8080
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8080"]
```

```bash
docker build -t ml-prediction-service:1.0 .
docker run -p 8080:8080 ml-prediction-service:1.0
```

Externalize the MLflow tracking URI for container deployment and configure artifact store access.

## Kubernetes deployment

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: ml-prediction
spec:
  replicas: 3
  selector:
    matchLabels:
      app: ml-prediction
  template:
    metadata:
      labels:
        app: ml-prediction
    spec:
      containers:
        - name: prediction
          image: ml-prediction-service:1.0
          ports:
            - containerPort: 8080
          resources:
            requests:
              cpu: "250m"
              memory: "512Mi"
            limits:
              cpu: "1"
              memory: "2Gi"
          readinessProbe:
            httpGet:
              path: /health
              port: 8080
          livenessProbe:
            httpGet:
              path: /health
              port: 8080
---
apiVersion: v1
kind: Service
metadata:
  name: ml-prediction-service
spec:
  selector:
    app: ml-prediction
  ports:
    - port: 8080
      targetPort: 8080
  type: ClusterIP
```

```bash
minikube image load ml-prediction-service:1.0
kubectl apply -f deployment.yaml
kubectl get deployments
kubectl get pods
kubectl get services
kubectl port-forward service/ml-prediction-service 8080:8080
```

The Kubernetes Service load-balances client requests across the three FastAPI/model pods defined above, so a pod restart or rolling update does not interrupt traffic.

# nexus-service.yaml

NodePort service that exposes the Nexus repository manager UI/API on port 32081 and the Docker hosted repository connector on port 32082.

```yaml
apiVersion: v1
kind: Service
metadata:
  name: nexus
spec:
  type: NodePort
  selector: { app: nexus }
  ports:
    - { name: http, port: 8081, targetPort: 8081, nodePort: 32081 }
    # Docker hosted repository connector; configure the matching HTTP connector
    # port (8082) on the Nexus Docker hosted repository before pushing images.
    - { name: docker, port: 8082, targetPort: 8082, nodePort: 32082 }
```

[Back to Final Project Discussion](https://kevinli-webbertech.github.io/blog/html/courses/dev_ops/homework/final_project_discussion.html)

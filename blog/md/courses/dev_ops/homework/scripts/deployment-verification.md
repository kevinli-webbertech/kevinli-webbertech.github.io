# Deployment Verification Transcript

This is a transcript of an end-to-end verification run of the manifests and
`deploy.sh` in this folder against a real Minikube cluster (Windows, Docker
driver). It confirms that the scripts apply cleanly, all three workloads roll
out, the MySQL ConfigMap/Secret credentials actually authenticate against
`mysql:8.4`, and Nexus/Jenkins respond over their Services. The cluster was
deleted after verification; this file is kept as a record of what was tested.

## 1. Tooling check

```text
$ Get-Command kubectl, minikube, docker

CommandType     Name
-----------     ----
Application     kubectl.exe
Application     minikube.exe
Application     docker.exe
```

Docker daemon was running (`docker info` reported a server version) and the
host had no pre-existing Minikube profile.

## 2. Start Minikube

```text
$ minikube start --driver=docker

* minikube v1.39.0 on Microsoft Windows 11 Pro 26H2
* Using the docker driver based on user configuration
* Using Docker Desktop driver with root privileges
* Starting "minikube" primary control-plane node in "minikube" cluster
* Pulling base image v0.0.51 ...
* Downloading Kubernetes v1.37.0 preload ...
* Preparing Kubernetes v1.37.0 on containerd 2.3.4 ...
* Configuring CNI (Container Networking Interface) ...
* Verifying Kubernetes components...
  - Using image gcr.io/k8s-minikube/storage-provisioner:v5
* Enabled addons: storage-provisioner, default-storageclass
* Done! kubectl is now configured to use "minikube" cluster and "default" namespace by default
```

```text
$ kubectl get nodes

NAME       STATUS   ROLES           AGE    VERSION
minikube   Ready    control-plane   2m9s   v1.37.0
```

## 3. Run `deploy.sh`

```text
$ ./deploy.sh

configmap/mysql-config created
secret/mysql-secret created
persistentvolumeclaim/mysql-pvc created
deployment.apps/mysql created
service/mysql-service created
deployment.apps/nexus created
service/nexus created
deployment.apps/jenkins created
service/jenkins created
networkpolicy.networking.k8s.io/allow-ci-and-database-traffic created
Waiting for deployment "mysql" rollout to finish: 0 of 1 updated replicas are available...
deployment "mysql" successfully rolled out
Waiting for deployment "nexus" rollout to finish: 0 of 1 updated replicas are available...
deployment "nexus" successfully rolled out
Waiting for deployment "jenkins" rollout to finish: 0 of 1 updated replicas are available...
deployment "jenkins" successfully rolled out

NAME                              STATUS   VOLUME                                     CAPACITY   ACCESS MODES   STORAGECLASS   AGE
persistentvolumeclaim/mysql-pvc   Bound    pvc-45203c44-9729-4821-81a0-dd4277079429   5Gi        RWO            standard       55s

NAME                      READY   UP-TO-DATE   AVAILABLE   AGE
deployment.apps/jenkins   1/1     1            1           54s
deployment.apps/mysql     1/1     1            1           55s
deployment.apps/nexus     1/1     1            1           54s

NAME                           READY   STATUS    RESTARTS   AGE
pod/jenkins-6cbf5f774f-8rwkr   1/1     Running   0          54s
pod/mysql-664d895649-l72nq     1/1     Running   0          55s
pod/nexus-5d6dc9f9b6-mwflv     1/1     Running   0          54s

NAME                    TYPE        CLUSTER-IP       EXTERNAL-IP   PORT(S)                          AGE
service/jenkins         NodePort    10.102.81.15     <none>        8080:32000/TCP,50000:32558/TCP   54s
service/mysql-service   ClusterIP   10.111.122.159   <none>        3306/TCP                         55s
service/nexus           NodePort    10.106.161.150   <none>        8081:32081/TCP,8082:32082/TCP    54s
```

The `mysql-pvc` claim bound, all three Deployments rolled out `1/1`, and the
`nexus` Service correctly exposes both the 8081 (UI/API) and 8082 (Docker
hosted repository connector) ports added to `nexus-deployment.yaml` /
`nexus-service.yaml` / `network-policy.yaml`.

## 4. Verify the MySQL ConfigMap/Secret credentials actually authenticate

```text
$ kubectl exec deployment/mysql -- sh -c \
    'MYSQL_PWD="$MYSQL_PASSWORD" mysql --protocol=TCP -h 127.0.0.1 \
     -u "$MYSQL_USER" "$MYSQL_DATABASE" \
     -e "SELECT 1 AS ok, current_user() AS user, database() AS db;"'

ok	user	db
1	myappuser@%	myappdb
```

This confirms `MYSQL_USER`/`MYSQL_DATABASE` from `mysql-configmap.yaml` and
`MYSQL_PASSWORD` from `mysql-secret.yaml` work together against the real
`mysql:8.4` instance (`caching_sha2_password` default auth plugin).

## 5. Verify Nexus and Jenkins respond

```text
$ kubectl port-forward service/nexus 18081:8081 18082:8082 &
$ Invoke-WebRequest http://127.0.0.1:18081/service/rest/v1/status
Nexus 8081 status: 200
```

```text
$ Invoke-WebRequest http://127.0.0.1:18082/
8082 (expected, not configured yet in Nexus UI): Unable to connect to the remote server
```

Port-forwarding to 8082 reached the pod and was refused *inside* the
container (confirmed in the port-forward log: `connect: connection refused`
on `localhost:8082` inside the Pod's network namespace), not a network/Service
problem. This is expected: the container port and Service port are reserved,
but Nexus itself only listens on 8082 once an admin creates the Docker hosted
repository with that HTTP connector port in the Nexus UI, as already
documented in
[Final Project Discussion](https://kevinli-webbertech.github.io/blog/html/courses/dev_ops/homework/final_project_discussion.html).

```text
$ kubectl port-forward service/jenkins 18080:8080 &
$ Invoke-WebRequest http://127.0.0.1:18080/login
Jenkins status: 200
```

## 6. Open the Jenkins UI to build the jar and run the job, and the Nexus URL to configure credentials

`kubectl port-forward` above only confirms the Services respond; it is not how you'd actually
sit down and use the UIs after `deploy.sh` finishes. Here is the URL to open in a browser for
each.

**Jenkins UI (build the jar / start the job)**

* Minikube: `minikube service jenkins --url` prints a tunnel URL (e.g.
  `http://127.0.0.1:<random-port>`) for the `jenkins` NodePort Service — open that in a browser.
* Any other cluster where the node IP is reachable: `http://<node-ip>:32000`, using the
  `nodePort: 32000` from `jenkins-service.yaml`.
* Sign in with the password from
  `kubectl exec deployment/jenkins -- cat /var/jenkins_home/secrets/initialAdminPassword`,
  create the Pipeline job, and click **Build Now** to build the jar and run the job.

**Nexus URL (for Jenkins credentials/configuration)**

* URL to put into the Jenkins `nexus-credentials` credential and Maven's
  `distributionManagement`/`settings.xml`: `http://nexus:8081` — this is the in-cluster Service
  DNS name and the Maven/API port from `nexus-service.yaml`, reachable only from Pods inside the
  cluster (which is what Jenkins needs).
* URL to open in your own browser to sign in to Nexus and create the repositories: `minikube
  service nexus --url` (Minikube) or `http://<node-ip>:32081` (any NodePort-reachable cluster),
  using `nodePort: 32081` from `nexus-service.yaml`.
* Retrieve the initial admin password with
  `kubectl exec deployment/nexus -- cat /nexus-data/admin.password`.

For the full step-by-step (creating the Jenkins credentials and Pipeline job, creating the Nexus
Maven and Docker hosted repositories, and the in-cluster networking rules), see the **Jenkins
setup** and **Nexus setup** sections of
[Final Project Discussion](https://kevinli-webbertech.github.io/blog/html/courses/dev_ops/homework/final_project_discussion.html).
For the plain-Docker (non-Kubernetes) walkthrough of wiring Jenkins to Nexus and publishing a
jar with `mvn deploy`, see
[Nexus Lab2: Jenkins Integration](https://kevinli-webbertech.github.io/blog/html/courses/dev_ops/nexus/labs/nexus_lab2_jenkins_integration.html).

## 7. Cleanup

```text
$ minikube delete

* Deleting "minikube" in docker ...
* Deleting container "minikube" ...
* Removing C:\Users\xlics\.minikube\machines\minikube ...
* Removed all traces of the "minikube" cluster.
```

## Result

| Check | Result |
| --- | --- |
| `deploy.sh` applies all manifests and rolls out mysql/nexus/jenkins | Pass |
| `mysql-pvc` binds | Pass |
| `nexus` Service exposes 8081 and 8082 | Pass |
| `myappuser` authenticates against `myappdb` with the `mysql-secret` password | Pass |
| Nexus UI/API (8081) responds | Pass (200) |
| Nexus Docker connector (8082) reachable at the network/Service level | Pass (needs one-time Nexus repository setup before use) |
| Jenkins (8080) responds | Pass (200) |

[Back to Final Project Discussion](https://kevinli-webbertech.github.io/blog/html/courses/dev_ops/homework/final_project_discussion.html)

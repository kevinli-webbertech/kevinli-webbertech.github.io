# Final Project Discussion

This solution deploys Jenkins LTS, Nexus, and MySQL on Minikube, then uses Jenkins to build a Spring Boot JAR, publish artifacts to Nexus, and update a Kubernetes deployment.

## Step 1 (Optional): Get familiar with the gs-spring-boot project

> **Java app working? Jump to Step 2.** Skip the local MySQL test unless MySQL is already installed on your host operating system. Once you’ve verified that your Java app runs locally with H2, go straight to Step 2 to test it against MySQL running in Kubernetes.

[`gs-spring-boot`](https://github.com/kevinli-webbertech/gs-spring-boot/tree/jenkin_nexus_k8s_integration) is the reference project used throughout this discussion for the Jenkins → Nexus → Docker → Kubernetes pipeline. Your own Spring Boot webapp (with MySQL connectivity, per the final project tasks) should follow the same build and deploy pattern.

The repository has no `README.md` yet — only a placeholder `readme.txt` — so there's no project README to link here.

Before wiring up Jenkins, build and run the JAR locally to confirm it works:

```bash
git clone --branch jenkin_nexus_k8s_integration https://github.com/kevinli-webbertech/gs-spring-boot.git
cd gs-spring-boot
./mvnw clean package -DskipTests
java -jar target/*.jar
```

With the app running, test it with a couple of API calls in another terminal:

```bash
curl http://localhost:8080/
# Expected: Greetings from Spring Boot!

curl http://localhost:8080/actuator/health
# Expected: {"status":"UP"}
```

Matching output confirms the JAR is running correctly. This branch also adds a JDBC-backed `messages` API (`Message`, `MessageRepository`, `MessageController`) backed by H2 locally and MySQL in Kubernetes — verify the database code works before moving on:

1. **Run the automated test.** `MessageControllerTest` drives a full CRUD cycle through `MockMvc` against the real `JdbcTemplate`/`MessageRepository` (nothing mocked), clearing `messages` before each run:

   ```bash
   ./mvnw test
   ```

2. **Exercise the API locally (H2).** With the JAR from above still running:

   ```bash
   curl -X POST http://localhost:8080/api/messages \
     -H 'Content-Type: application/json' -d '{"content":"hello db"}'
   # 201 {"id":1,"content":"hello db","createdAt":"..."}

   curl http://localhost:8080/api/messages
   # 200 [{"id":1,"content":"hello db",...}]

   curl -X PUT http://localhost:8080/api/messages/1 \
     -H 'Content-Type: application/json' -d '{"content":"updated"}'
   # 200 {"id":1,"content":"updated",...}

   curl -i -X DELETE http://localhost:8080/api/messages/1
   # 204, then GET /api/messages/1 should 404
   ```

   A generated `id`/`createdAt` on POST, plus the row reappearing on GET, confirms writes hit the database rather than an in-memory stub.

3. **Exercise the API locally against real MySQL.** This is the closest local check to the `kubernetes` profile:

   ```bash
   mysql -u root -p -e "CREATE DATABASE spring_boot_db; CREATE USER 'springapp'@'%' IDENTIFIED BY 'replace-me'; GRANT ALL ON spring_boot_db.* TO 'springapp'@'%';"

   export SPRING_PROFILES_ACTIVE=kubernetes
   export SPRING_DATASOURCE_URL='jdbc:mysql://127.0.0.1:3306/spring_boot_db?useSSL=false&allowPublicKeyRetrieval=true&serverTimezone=UTC'
   export SPRING_DATASOURCE_USERNAME=springapp
   export SPRING_DATASOURCE_PASSWORD=replace-me
   java -jar target/spring-boot-complete-0.0.1-SNAPSHOT.jar
   ```

   Repeat the `curl` calls from step 2, then confirm the row directly in MySQL, bypassing the app entirely:

   ```bash
   mysql -u springapp -p spring_boot_db -e "SELECT * FROM messages;"
   ```

### Deploy the JAR to Minikube manually

From the `gs-spring-boot` repository root, stop the local Java process, then package the JAR and build a Java 17 runtime image directly in Minikube. This first rollout uses the app's default H2 database.

```bash
minikube start
kubectl config use-context minikube
./mvnw clean package

cat > Dockerfile.manual <<'EOF'
FROM eclipse-temurin:17-jre
WORKDIR /app
COPY target/spring-boot-complete-0.0.1-SNAPSHOT.jar app.jar
ENTRYPOINT ["java", "-jar", "app.jar"]
EOF

minikube image build -t spring-boot-manual:1 -f Dockerfile.manual .
```

Apply the Deployment in the same namespace where you will deploy MySQL in Step 2:

```bash
kubectl apply -f - <<'EOF'
apiVersion: apps/v1
kind: Deployment
metadata:
  name: webapp
spec:
  replicas: 1
  selector:
    matchLabels:
      app: webapp
  template:
    metadata:
      labels:
        app: webapp
    spec:
      containers:
        - name: webapp
          image: spring-boot-manual:1
          imagePullPolicy: Never
          ports:
            - containerPort: 8080
          readinessProbe:
            httpGet:
              path: /actuator/health
              port: 8080
EOF

kubectl rollout status deployment/webapp --timeout=180s
kubectl port-forward deployment/webapp 8080:8080
```

In another terminal, run `curl -fsS http://localhost:8080/actuator/health` and check for `"status":"UP"`. Stop the port-forward with Ctrl+C before moving on.

## Step 2: Deploy MySQL and verify the application in Kubernetes

From the `gs-spring-boot` repository root, verify that you’re on the `jenkin_nexus_k8s_integration` branch and enter `k8s_deployment_scripts`.

```text
bash-3.2$ git branch
  CSIT314_SESSION1_branch
  gabby_branch
* jenkin_nexus_k8s_integration
  main

bash-3.2$ cd k8s_deployment_scripts/
bash-3.2$ ls
deploy.sh                mysql-configmap.yaml    mysql-secret.yaml    nexus-deployment.yaml
jenkins-deployment.yaml  mysql-deployment.yaml  mysql-service.yaml   nexus-service.yaml
jenkins-service.yaml     mysql-pvc.yaml         network-policy.yaml

bash-3.2$ pwd
/Users/xiaofengli/code/gs-spring-boot/k8s_deployment_scripts
```

Edit the placeholder passwords in your local copy of `mysql-secret.yaml` before the first deployment. The ConfigMap supplies `myappdb` and `myappuser` by default. MySQL uses those settings and the Secret to initialize an empty volume. If `mysql-pvc` already contains a database, use the credentials and database configured in that instance.

```bash
kubectl apply -f mysql-configmap.yaml -f mysql-secret.yaml -f mysql-pvc.yaml
kubectl apply -f mysql-service.yaml -f mysql-deployment.yaml
kubectl rollout status deployment/mysql --timeout=180s
kubectl get pvc mysql-pvc
kubectl get service mysql-service
```

### Verify MySQL in Minikube

1. **Start or resume Minikube.** If the cluster is stopped, run `minikube start` before applying the manifests above. In the captured run, Minikube resumed the existing cluster and configured `kubectl` to use it.
2. **Check the Pod and storage.** Run `kubectl get pods` and confirm the MySQL Pod is `1/1` and `Running`. Check that `mysql-pvc` is `Bound` in the earlier output. Jenkins, Nexus, and `hello-node` also appear in the example because they were already deployed in that cluster.
3. **Confirm the password reaches the container.** Check that the environment variable is populated while keeping the value out of terminal output.

   ```bash
   kubectl exec deployment/mysql -- sh -c \
     'test -n "$MYSQL_PASSWORD" && printf "%s\n" "MYSQL_PASSWORD is set"'
   ```

4. **Authenticate and run a query over TCP.** Run the query inside the MySQL Pod using the configured application credentials and database.

   ```bash
   kubectl exec deployment/mysql -- sh -c \
     'MYSQL_PWD="$MYSQL_PASSWORD" mysql --protocol=TCP -h 127.0.0.1 -u "$MYSQL_USER" "$MYSQL_DATABASE" -e "SELECT 1; SELECT NOW() AS server_time;"'
   ```

   The first result has a column heading of `1` and a returned value of `1`. The second result, `server_time`, shows the current timestamp in the MySQL session's time zone. If the query fails during initialization, check `kubectl logs deployment/mysql` and retry. The webapp check below verifies connectivity through `mysql-service`.

The first capture shows a manual `minikube start`. Once startup completes, `kubectl` is configured to use the Minikube cluster and its default namespace.

![Terminal output from minikube start showing Kubernetes ready](/blog/md/courses/dev_ops/k8s/images/minikube-start-verification.png)

Now run `./deploy.sh` from the scripts directory. The next capture shows the script invoking Minikube and pulling the base image during startup.

![Terminal output from deploy.sh showing Minikube startup and the base image pull](/blog/md/courses/dev_ops/k8s/images/deploy-script-minikube-start.svg)

Once `deploy.sh` finishes, run `kubectl get pods` to confirm that MySQL, Jenkins, and Nexus are each `1/1` and `Running`. Then run the MySQL query from step 4. The next capture shows both checks, with `SELECT 1;` returning `1` after authenticating with the application credentials.

![kubectl get pods showing running Pods, followed by a successful MySQL SELECT 1 query](/blog/md/courses/dev_ops/k8s/images/mysql-pods-query-verification.png)

The final terminal excerpt shows the example password from the lab manifest. Use the check in step 3 for credentials you set yourself.

```bash
kubectl exec deployment/mysql -- sh -c 'echo $MYSQL_PASSWORD'
```

![Terminal output showing the example MySQL lab password from mysql-secret.yaml](/blog/md/courses/dev_ops/k8s/images/mysql-lab-password-output.svg)

Switch the Step 1 Deployment to the `kubernetes` Spring profile. The Pod reads the database name and username from the ConfigMap and the password from the Secret. Keep `MYSQL_DATABASE` above `SPRING_DATASOURCE_URL` so Kubernetes can expand it in the JDBC URL.

```bash
kubectl patch deployment webapp --type=strategic --patch "$(cat <<'EOF'
spec:
  template:
    spec:
      containers:
        - name: webapp
          env:
            - name: MYSQL_DATABASE
              valueFrom:
                configMapKeyRef:
                  name: mysql-config
                  key: MYSQL_DATABASE
            - name: SPRING_PROFILES_ACTIVE
              value: kubernetes
            - name: SPRING_DATASOURCE_URL
              value: 'jdbc:mysql://mysql-service:3306/$(MYSQL_DATABASE)?useSSL=false&allowPublicKeyRetrieval=true&serverTimezone=UTC'
            - name: SPRING_DATASOURCE_USERNAME
              valueFrom:
                configMapKeyRef:
                  name: mysql-config
                  key: MYSQL_USER
            - name: SPRING_DATASOURCE_PASSWORD
              valueFrom:
                secretKeyRef:
                  name: mysql-secret
                  key: MYSQL_PASSWORD
EOF
)"
kubectl rollout status deployment/webapp --timeout=180s
kubectl port-forward deployment/webapp 8080:8080
```

Leave the port-forward running. In a second terminal, create a message through the application, then query the MySQL Pod directly:

```bash
curl -fsS http://localhost:8080/actuator/health
curl -fsS -X POST http://localhost:8080/api/messages   -H 'Content-Type: application/json' -d '{"content":"from k8s"}'

kubectl exec deployment/mysql -- sh -c   'MYSQL_PWD="$MYSQL_PASSWORD" mysql --protocol=TCP -h 127.0.0.1 -u "$MYSQL_USER" "$MYSQL_DATABASE" -e "SELECT id, content FROM messages ORDER BY id DESC LIMIT 10;"'
```

Match the ID and content from the POST response to the MySQL row. This confirms that the webapp wrote through `mysql-service` to the MySQL Pod. Capture the matching outputs for the final report.


## Deployment flow

1. Check out source code from GitHub.
2. Run Maven tests and package the JAR.
3. Publish the JAR to a Nexus Maven hosted repository.
4. Build and push a container image to a Nexus Docker hosted registry.
5. Update the Kubernetes Deployment and wait for its rollout.

The `gs-spring-boot` Jenkinsfile runs checkout, test, package, and archive stages, then **publishes the JAR to Nexus**, **builds and pushes a container image**, and **deploys the image to Kubernetes** after artifact archiving.

## Jenkinsfile

Use the `gs-spring-boot` pipeline definition. Note the branch: `main`'s
Jenkinsfile doesn't yet have the Nexus-publish/Docker-push/Kubernetes-deploy
stages, so use `jenkin_nexus_k8s_integration` (the branch cloned in Step 1):

```text
https://github.com/kevinli-webbertech/gs-spring-boot/blob/jenkin_nexus_k8s_integration/Jenkinsfile
```

## Kubernetes files

All manifests and the deployment script are rendered as individual pages below:

* [`jenkins-deployment.yaml`](https://kevinli-webbertech.github.io/blog/html/courses/dev_ops/homework/scripts/jenkins-deployment-yaml.html) and [`jenkins-service.yaml`](https://kevinli-webbertech.github.io/blog/html/courses/dev_ops/homework/scripts/jenkins-service-yaml.html)
* [`nexus-deployment.yaml`](https://kevinli-webbertech.github.io/blog/html/courses/dev_ops/homework/scripts/nexus-deployment-yaml.html) and [`nexus-service.yaml`](https://kevinli-webbertech.github.io/blog/html/courses/dev_ops/homework/scripts/nexus-service-yaml.html)
* [`mysql-configmap.yaml`](https://kevinli-webbertech.github.io/blog/html/courses/dev_ops/homework/scripts/mysql-configmap-yaml.html), [`mysql-secret.yaml`](https://kevinli-webbertech.github.io/blog/html/courses/dev_ops/homework/scripts/mysql-secret-yaml.html), [`mysql-pvc.yaml`](https://kevinli-webbertech.github.io/blog/html/courses/dev_ops/homework/scripts/mysql-pvc-yaml.html), [`mysql-deployment.yaml`](https://kevinli-webbertech.github.io/blog/html/courses/dev_ops/homework/scripts/mysql-deployment-yaml.html), and [`mysql-service.yaml`](https://kevinli-webbertech.github.io/blog/html/courses/dev_ops/homework/scripts/mysql-service-yaml.html)
* [`network-policy.yaml`](https://kevinli-webbertech.github.io/blog/html/courses/dev_ops/homework/scripts/network-policy-yaml.html)
* [`deploy.sh`](https://kevinli-webbertech.github.io/blog/html/courses/dev_ops/homework/scripts/deploy-sh.html)

The source files live together in [`blog/md/courses/dev_ops/homework/scripts/`](https://github.com/kevinli-webbertech/kevinli-webbertech.github.io/tree/main/blog/md/courses/dev_ops/homework/scripts) in the repository. Download them into one directory and run the deployment from there:

```bash
chmod +x deploy.sh
./deploy.sh
```

This example shows the first lines of `deploy.sh` as it starts Minikube and pulls the base image. Wait for the script to finish before running the checks under **Step 4: Testing**.

![Terminal output from deploy.sh showing Minikube startup and the base image pull](/blog/md/courses/dev_ops/k8s/images/deploy-script-minikube-start.svg)

## Test services from your workstation

`deploy.sh` creates the Kubernetes resources for MySQL, Jenkins, and Nexus. Run the port-forwards below separately to open localhost endpoints. The webapp Deployment is created in Step 1.

- **Webapp on local port 8080** — `kubectl port-forward --address 127.0.0.1 deployment/webapp 8080:8080`. The health endpoint is `http://127.0.0.1:8080/actuator/health`. After configuring the Kubernetes Spring profile in Step 2, use the MySQL-backed API at `http://127.0.0.1:8080/api/messages`.
- **Jenkins UI on local port 8083** — `kubectl port-forward --address 127.0.0.1 service/jenkins 8083:8080`. Open your browser at [http://127.0.0.1:8083](http://127.0.0.1:8083). The forward maps local port **8083** to Jenkins Service port **8080**.
- **Nexus UI and Maven on port 8081** — Run `kubectl port-forward --address 127.0.0.1 service/nexus 8081:8081 8082:8082` and open [Nexus](http://127.0.0.1:8081).
- **Nexus Docker registry on port 8082** — Enable the HTTP connector on port **8082** in the Nexus Docker hosted repository. For container image pushes and pulls from your workstation, use `127.0.0.1:8082` with the Nexus port-forward above running. Jenkins uses `nexus:8082` from inside Kubernetes.
- **MySQL** — For an optional connection from a local MySQL client, run `kubectl port-forward --address 127.0.0.1 service/mysql-service 3307:3306` and connect over TCP to `127.0.0.1:3307` with your lab database credentials. The webapp uses `mysql-service:3306` inside Kubernetes.

Keep each forward running in its own terminal and press Ctrl+C when finished. These addresses work from the workstation running `kubectl`. If the webapp forward from an earlier step is still running, reuse it.

### Test the webapp's MySQL-backed API

With the webapp forward running and the Kubernetes Spring profile configured, run these commands from another terminal:

```bash
curl -fsS http://127.0.0.1:8080/actuator/health
curl -fsS -X POST http://127.0.0.1:8080/api/messages \
  -H 'Content-Type: application/json' \
  -d '{"content":"MySQL API smoke test"}'
curl -fsS http://127.0.0.1:8080/api/messages
```

Expect the health response to include `"status":"UP"`. The POST returns the saved message with an ID. Confirm that the GET response contains that same ID and content, then match them against the direct MySQL query in Step 2 to verify the write reached MySQL.

## Step 3: Set up Jenkins

1. Open Jenkins with `minikube service jenkins --url`.
2. Get the initial password:

   ```bash
   kubectl exec deployment/jenkins -- cat /var/jenkins_home/secrets/initialAdminPassword
   ```

3. Install suggested plugins and create the administrator account.
4. Add Jenkins credentials named `nexus-credentials` and `kubeconfig-credentials`.
5. Create a Pipeline job for `https://github.com/kevinli-webbertech/gs-spring-boot`, set the branch specifier to `*/jenkin_nexus_k8s_integration` (Jenkins checks out `main` by default, which lacks the Nexus/Docker/Kubernetes stages), and select its `Jenkinsfile`.
6. Run **Build Now** and capture screenshots of checkout, test, package, Nexus publishing, image push, and rollout.

## Nexus setup

Open Nexus with `minikube service nexus --url`. Retrieve its initial password with:

```bash
kubectl exec deployment/nexus -- cat /nexus-data/admin.password
```

Sign in as `admin`, change the password, then create a Maven hosted repository for the JAR. For the Docker image, a Nexus **Docker hosted** repository needs its own dedicated HTTP connector port, separate from the 8081 UI/API port — Nexus cannot serve the Docker Registry v2 API on the same port as the UI. Create the Docker hosted repository and, in its **Repository Connectors** section, enable the HTTP connector on port **8082** (this matches the extra container/service port already added in `nexus-deployment.yaml` and `nexus-service.yaml`). Replace all placeholder passwords before using this outside a local demonstration.

Jenkins (and `docker` CLI testing from your workstation) then push images to the Docker hosted repository at `nexus:8082` in-cluster, or `$(minikube ip):32082` from outside the cluster.

## Networking

Kubernetes provides in-cluster networking and Service DNS. Jenkins can reach Nexus's Maven/API port at `http://nexus:8081` and its Docker hosted repository connector at `nexus:8082`; the web application reaches MySQL at `mysql-service:3306`. `network-policy.yaml` explicitly permits Jenkins-to-Nexus traffic on TCP 8081 and 8082, and Jenkins/webapp-to-MySQL traffic on TCP 3306, when the CNI supports NetworkPolicy enforcement.

## Step 4: Testing

```bash
kubectl get pods,deployments,svc,pvc,networkpolicy
kubectl rollout status deployment/mysql
kubectl rollout status deployment/nexus
kubectl rollout status deployment/jenkins
kubectl logs deployment/jenkins
kubectl logs deployment/nexus
```

Expected result: the MySQL, Nexus, and Jenkins Pods are `Running` and `1/1` Ready; each deployment completes its rollout; `mysql-pvc` is `Bound`; and the three Services plus `allow-ci-and-database-traffic` NetworkPolicy exist.

For a worked example of this full checklist against a real Minikube cluster — including the `deploy.sh` output and a credential check confirming `myappuser` authenticates against `myappdb` — see the [deployment verification transcript](https://kevinli-webbertech.github.io/blog/html/courses/dev_ops/homework/deployment-verification.html).

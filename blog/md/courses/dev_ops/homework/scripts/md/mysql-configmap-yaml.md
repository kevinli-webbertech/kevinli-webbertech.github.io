# mysql-configmap.yaml

ConfigMap holding the non-secret MySQL database name and username.

```yaml
apiVersion: v1
kind: ConfigMap
metadata: { name: mysql-config }
data:
  MYSQL_DATABASE: myappdb
  MYSQL_USER: myappuser
```

`mysql-deployment.yaml` pins `mysql:8.4`, which creates `MYSQL_USER` with the
default `caching_sha2_password` authentication plugin. Any JDBC client (for
example a Spring Boot webapp) must connect with `allowPublicKeyRetrieval=true`
(or TLS) or it will fail with "Public Key Retrieval is not allowed" — see the
`SPRING_DATASOURCE_URL` example in
[Final Project Discussion](https://kevinli-webbertech.github.io/blog/html/courses/dev_ops/homework/final_project_discussion.html).

[Back to Final Project Discussion](https://kevinli-webbertech.github.io/blog/html/courses/dev_ops/homework/final_project_discussion.html)

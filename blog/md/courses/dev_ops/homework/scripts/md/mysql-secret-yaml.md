# mysql-secret.yaml

Opaque secret for the MySQL root and application passwords. Replace both placeholder passwords before using this outside a local demonstration.

```yaml
# mysql-deployment.yaml pins mysql:8.4, which authenticates new accounts with
# caching_sha2_password by default. JDBC clients connecting without TLS must
# add allowPublicKeyRetrieval=true to the JDBC URL or they will fail with
# "Public Key Retrieval is not allowed".
apiVersion: v1
kind: Secret
metadata: { name: mysql-secret }
type: Opaque
stringData:
  MYSQL_ROOT_PASSWORD: ChangeRootPassword123!
  MYSQL_PASSWORD: ChangeUserPassword123!
```

See
[Final Project Discussion](https://kevinli-webbertech.github.io/blog/html/courses/dev_ops/homework/final_project_discussion.html)
for the working `SPRING_DATASOURCE_URL` that accounts for the authentication
plugin noted above.

[Back to Final Project Discussion](https://kevinli-webbertech.github.io/blog/html/courses/dev_ops/homework/final_project_discussion.html)

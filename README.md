# Asistente RAG
## Introducción

## Deploy development
### Postgres DB
Se utiliza la extensión PGVector.

#### Deploy con Docker
Se puede desplegar con la imagen de [pgvector](https://github.com/pgvector/pgvector).

```
docker run -e POSTGRES_USER=<user> \
           -e POSTGRES_PASSWORD=<pass> \
           -e POSTGRES_DB=<db> \
           --name my_postgres \
           -p 5432:5432 \
           -d pgvector/pgvector
```

Los valores de las variables` POSTGRES_*` deben coincidir o consumirse de las variables de ambiente definidas. Ver [.env.example](./.env.example).

#### Agregar extensión pgvector

```
psql -h localhost -U myuser -d mydatabase -p 5432
```

```
# CREATE EXTENSION vector;
```


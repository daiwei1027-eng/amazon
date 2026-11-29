.DEFAULT_GOAL := help
DUCKDB_HEALTH_CMD := docker compose exec -T duckdb python server.py --healthcheck

.PHONY: config up up-duckdb down status logs train test health health-duckdb help
help:
	@echo Available commands:
	@echo   make config         - Validate Docker Compose configuration
	@echo   make up             - Start MinIO, MLflow and DuckDB, then wait for readiness
	@echo   make up-duckdb      - Build and start DuckDB, then wait for it to be ready
	@echo   make down           - Stop all services and keep their data volumes
	@echo   make status         - Show service status
	@echo   make logs           - Show MLflow logs
	@echo   make train          - Run training or baseline evaluation
	@echo   make test           - Run ordinary tests
	@echo   make health         - Check MinIO, MLflow and DuckDB
	@echo   make health-duckdb  - Run an authenticated DuckDB health query
	@echo   make help           - Show this help
config:
	docker compose config --quiet

up:
	docker compose up -d --build --wait

up-duckdb:
	docker compose up -d --build --wait duckdb

down:
	docker compose down

status:
	docker compose ps

logs:
	docker compose logs --tail 50 mlflow

train:
	python -m scripts.train

test:
	python -m pytest tests -q
health:
	@echo Checking MLflow...
	@curl.exe -fsS --connect-timeout 2 --max-time 5 -o NUL http://127.0.0.1:5000/health
	@echo Checking MinIO API...
	@curl.exe -fsS --connect-timeout 2 --max-time 5 -o NUL http://127.0.0.1:9000/minio/health/ready
	@echo Checking MinIO Console...
	@curl.exe -fsS --connect-timeout 2 --max-time 5 -o NUL http://127.0.0.1:9001/
	@echo Checking DuckDB...
	@$(DUCKDB_HEALTH_CMD)
	@echo All health checks passed.

health-duckdb:
	$(DUCKDB_HEALTH_CMD)

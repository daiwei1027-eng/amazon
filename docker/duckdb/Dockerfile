FROM python:3.12-slim

WORKDIR /app
RUN python -m pip install --no-cache-dir \
    duckdb==2.0.0 \
    duckdb-core-ext-httpfs==2.0.0 \
    duckdb-core-ext-quack==2.0.0

COPY server.py .
RUN python -c "from server import connect; connect().close()"
CMD ["python", "-u", "server.py"]

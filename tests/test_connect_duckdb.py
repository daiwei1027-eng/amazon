"""通过环境变量或项目 .env 显式开启 DuckDB Quack 集成测试。"""

import os
from pathlib import Path

import pytest
from dotenv import dotenv_values


run_duckdb_tests = os.environ.get("RUN_DUCKDB_TESTS")
if run_duckdb_tests is None:
    env_path = Path(__file__).resolve().parents[1] / ".env"
    run_duckdb_tests = dotenv_values(env_path).get("RUN_DUCKDB_TESTS")


@pytest.mark.skipif(
    run_duckdb_tests != "1",
    reason="在环境变量或项目 .env 中设置 RUN_DUCKDB_TESTS=1",
)
def test_connect_duckdb():
    from scripts.connect_duckdb import connect_duckdb

    with connect_duckdb() as connection:
        result = connection.execute(
            "SELECT * FROM evaluation.query('SELECT 1')"
        ).fetchone()

    assert result == (1,)

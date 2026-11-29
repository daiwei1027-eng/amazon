import os
from pathlib import Path

import duckdb
import yaml
from dotenv import dotenv_values
from duckdb_core_ext_quack import get_extensions_dir


def connect_duckdb(
    uri: str | None = None,
) -> duckdb.DuckDBPyConnection:
    project_root = Path(__file__).resolve().parents[1]
    if uri is None:
        config_path = project_root / "configs" / "default.yaml"
        with config_path.open(encoding="utf-8") as file:
            config = yaml.safe_load(file)
        duckdb_config = config["services"]["duckdb"]
        host = duckdb_config["host"]
        port = duckdb_config["ports"]["quack"]
        uri = f"quack:{host}:{port}"

    env_path = project_root / ".env"
    token = os.environ.get("DUCKDB_QUACK_TOKEN") or dotenv_values(env_path).get(
        "DUCKDB_QUACK_TOKEN"
    )
    if not token:
        raise RuntimeError("Set DUCKDB_QUACK_TOKEN in the environment or project .env")

    connection = duckdb.connect(
        config={
            "extension_directories": [str(get_extensions_dir())],
            "autoinstall_known_extensions": False,
        },
    )
    try:
        connection.execute("LOAD httpfs")
        connection.execute("LOAD quack")
        connection.execute("ATTACH ? AS evaluation (TOKEN ?)", [uri, token])
    except Exception:
        connection.close()
        raise
    return connection

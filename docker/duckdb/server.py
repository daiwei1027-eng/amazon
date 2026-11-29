import os
import signal
import sys
from threading import Event

import duckdb
from duckdb_core_ext_quack import get_extensions_dir


LISTEN_URI = "quack:0.0.0.0:9494"
HEALTH_URI = "quack:127.0.0.1:9494"


def connect(path: str = ":memory:") -> duckdb.DuckDBPyConnection:
    database = duckdb.connect(
        path,
        config={
            "extension_directories": [str(get_extensions_dir())],
            "autoinstall_known_extensions": False,
        },
    )
    try:
        database.execute("LOAD httpfs")
        database.execute("LOAD quack")
    except Exception:
        database.close()
        raise
    return database


def serve(token: str) -> None:
    stop = Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())

    with connect(os.environ["DUCKDB_PATH"]) as database:
        database.execute("SET VARIABLE service_token = ?", [token])
        database.execute(
            """
            CALL quack_serve(
                ?, token := getvariable('service_token'),
                allow_other_hostname := true, disable_ssl := true
            )
            """,
            [LISTEN_URI],
        )
        database.execute("RESET VARIABLE service_token")
        print("DuckDB Quack listening on port 9494")
        try:
            stop.wait()
        finally:
            database.execute("CALL quack_stop(?)", [LISTEN_URI])


def check_health(token: str) -> None:
    with connect() as client:
        result = client.execute(
            "SELECT * FROM quack_query(?, 'SELECT 1', token := ?)",
            [HEALTH_URI, token],
        ).fetchone()
    if result != (1,):
        raise SystemExit("DuckDB did not return the expected health query result")


if __name__ == "__main__":
    token = os.environ.get("DUCKDB_QUACK_TOKEN", "")
    if len(token) < 4:
        raise SystemExit("Set DUCKDB_QUACK_TOKEN in the project .env file")
    if sys.argv[1:] == ["--healthcheck"]:
        check_health(token)
    else:
        serve(token)

import json
import os
from pathlib import Path

import pytest
from tests.persistence_postgresql._fixture import clear_task_schemas


def pytest_addoption(parser):
    parser.addoption("--postgres-container", action="store", default=None,
                     help="Deprecated; use HERMES_PG_TEST_FIXTURE for a disposable task database")


@pytest.fixture(scope="session")
def pg_fixture():
    fixture = os.environ.get("HERMES_PG_TEST_FIXTURE")
    if not fixture:
        pytest.skip("HERMES_PG_TEST_FIXTURE must name a private disposable PostgreSQL fixture")
    return json.loads(Path(fixture).read_text())


@pytest.fixture
def pg_roles(pg_fixture):
    values = pg_fixture
    try:
        migration_dsn = values["dsns"]["semantier_migrate"]
        app_dsn = values["dsns"]["semantier_app"]
        app_role = values["app_role"]
        expected_database = values["task_database"]
    except KeyError as exc:
        pytest.fail(f"PostgreSQL task fixture lacks {exc.args[0]}")
    clear_task_schemas(migration_dsn, expected_database)
    yield migration_dsn, app_dsn, app_role
    clear_task_schemas(migration_dsn, expected_database)


@pytest.fixture(scope="session")
def second_pg_login(pg_fixture):
    try:
        return pg_fixture["dsns"]["second_app"], pg_fixture["second_app_role"]
    except KeyError as exc:
        pytest.fail(f"PostgreSQL hosted fixture lacks {exc.args[0]}")

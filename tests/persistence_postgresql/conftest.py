import json
import os
from pathlib import Path

import pytest


def pytest_addoption(parser):
    parser.addoption("--postgres-container", action="store", default=None,
                     help="Deprecated; use HERMES_PG_TEST_FIXTURE for a disposable task database")


@pytest.fixture(scope="session")
def pg_roles():
    fixture = os.environ.get("HERMES_PG_TEST_FIXTURE")
    if not fixture:
        pytest.skip("HERMES_PG_TEST_FIXTURE must name a private disposable PostgreSQL fixture")
    values = json.loads(Path(fixture).read_text())
    try:
        return values["dsns"]["semantier_migrate"], values["dsns"]["semantier_app"], values["app_role"]
    except KeyError as exc:
        pytest.fail(f"PostgreSQL task fixture lacks {exc.args[0]}")

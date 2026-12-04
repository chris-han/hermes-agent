import subprocess

import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--postgres-container", action="store", default=None,
        help="Local PostgreSQL container used by the explicit real-database conformance lane",
    )


@pytest.fixture(scope="session")
def real_postgres_dsn(request):
    container = request.config.getoption("--postgres-container")
    if not container:
        pytest.skip("--postgres-container is required for the real PostgreSQL lane")
    output = subprocess.run(
        ["docker", "inspect", container, "--format", "{{range .Config.Env}}{{println .}}{{end}}"],
        check=True, capture_output=True, text=True,
    ).stdout
    values = dict(line.split("=", 1) for line in output.splitlines() if "=" in line)
    try:
        user, password, database = (values[key] for key in ("POSTGRES_USER", "POSTGRES_PASSWORD", "POSTGRES_DB"))
    except KeyError as exc:
        pytest.fail(f"PostgreSQL container lacks {exc.args[0]}")
    return f"postgresql://{user}:{password}@127.0.0.1:55461/{database}"

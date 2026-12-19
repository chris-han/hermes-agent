"""Opt-in connection to an existing trusted, local Core SQLite database."""

from urllib.parse import urlsplit


def connect_local_ontology(endpoint: str, credential: str | None):
    address = urlsplit(endpoint)
    if (
        address.scheme != "sqlite-rpc" or address.hostname != "127.0.0.1"
        or address.port is None or address.port == 0 or address.username is not None
        or address.path or address.query or address.fragment
    ):
        raise ValueError("ONTOLOGY_SQLITE_RPC_REQUIRES_EXPLICIT_LOOPBACK_ENDPOINT")
    if not credential:
        raise ValueError("ONTOLOGY_SQLITE_RPC_CREDENTIAL_REQUIRED")
    try:
        from sqlite_rpc import connect
    except ModuleNotFoundError as error:
        if error.name != "sqlite_rpc":
            raise
        raise ValueError("ONTOLOGY_SQLITE_RPC_PACKAGE_NOT_INSTALLED") from error

    connection = connect(endpoint, credential)
    try:
        connection.execute("SELECT artifact_ref FROM ontology_build_artifacts LIMIT 0").close()
        # Validate the server's actual Store contract now rather than after a mutation.
        if connection.in_transaction:
            raise ValueError("ONTOLOGY_SQLITE_RPC_EXPECTED_IDLE_CONNECTION")
    except BaseException:
        connection.close()
        raise
    return connection

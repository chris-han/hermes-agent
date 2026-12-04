"""Bundled PostgreSQL provider for the selected native repository slice."""

from persistence.core.provider import PersistenceProvider


class PostgreSQLProvider(PersistenceProvider):
    name = "postgresql"

    def assemble(self, stores, settings, *, read_only=False, read_patience_s=None,
                 check_drift=False, pinned_resolver=None):
        from persistence.postgresql import PostgreSQLBackend
        from ._scope import resolve_profile_scope

        if any(settings.values()):
            raise ValueError("PostgreSQL store authority is supplied by the host resolver")
        return PostgreSQLBackend(
            stores, read_only=read_only, read_patience_s=read_patience_s, check_drift=check_drift,
            scope_resolver=resolve_profile_scope, pinned_resolver=pinned_resolver,
        )

    def storage_health(self, scope, settings):
        raise NotImplementedError("storage health is outside the PostgreSQL repository slice")


def register(ctx):
    ctx.register_persistence_provider(PostgreSQLProvider())

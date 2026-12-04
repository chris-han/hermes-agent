"""Bundled PostgreSQL provider registration for the selected native repository slice."""


def register(ctx):
    from persistence.postgresql import PostgreSQLBackend
    from ._scope import resolve_profile_scope as governed_scope

    def assemble(stores, *, read_only=False, read_patience_s=None):
        return PostgreSQLBackend(stores, read_only=read_only, read_patience_s=read_patience_s,
                                 scope_resolver=governed_scope)

    ctx.register_persistence_backend(assemble)

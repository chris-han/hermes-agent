"""Bundled PostgreSQL provider registration for the selected native repository slice."""


def register(ctx):
    from persistence.postgresql import PostgreSQLBackend
    from ._scope import resolve_profile_scope as governed_scope

    def assemble(stores, *, read_only=False, read_patience_s=None, pinned_resolver=None):
        # The embedding host supplies an authorized pin-to-store and credential lookup.
        options = {}
        if pinned_resolver is not None:
            options["pinned_resolver"] = pinned_resolver
        return PostgreSQLBackend(stores, read_only=read_only, read_patience_s=read_patience_s,
                                 scope_resolver=governed_scope, **options)

    ctx.register_persistence_backend(assemble)

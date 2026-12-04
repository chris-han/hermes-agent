"""Scoped PostgreSQL persistence provider.

The provider binds one governed PostgreSQL schema to one immutable profile scope.  It
never creates a schema and never falls back to the SQLite provider.
"""

from ._backend import PostgreSQLBackend

__all__ = ["PostgreSQLBackend"]

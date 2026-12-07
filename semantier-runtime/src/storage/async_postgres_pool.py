"""Bounded process-owned PostgreSQL connections for one ASGI service."""

from contextlib import asynccontextmanager

from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool, ConnectionPool


class PostgresPool:
    """Bounded synchronous pool with idle transaction reset on every lease."""

    def __init__(self, dsn: str, *, max_size: int = 8, name: str = "semantier-runtime-sync"):
        if not isinstance(dsn, str) or not dsn or not 1 <= max_size <= 32:
            raise ValueError("bounded PostgreSQL pool configuration required")
        self._pool = ConnectionPool(
            dsn,
            min_size=1,
            max_size=max_size,
            timeout=5,
            max_idle=60,
            kwargs={"row_factory": dict_row},
            configure=self._configure,
            open=False,
            name=name,
        )
        self._pool.open()

    @staticmethod
    def _configure(connection):
        connection.execute("SET TIME ZONE 'UTC'")
        connection.commit()

    def connection(self):
        return self._pool.connection()

    def close(self):
        self._pool.close()


class AsyncPostgresPool:
    """Lazy pool shared by Gateway and Billing owners in one event loop."""

    def __init__(self, dsn: str, *, max_size: int = 8):
        if not isinstance(dsn, str) or not dsn or not 1 <= max_size <= 32:
            raise ValueError("bounded PostgreSQL pool configuration required")
        self._pool = AsyncConnectionPool(
            dsn,
            min_size=1,
            max_size=max_size,
            timeout=5,
            max_idle=60,
            kwargs={"row_factory": dict_row},
            configure=self._configure,
            close_returns=True,
            open=False,
            name="semantier-runtime",
        )

    @staticmethod
    async def _configure(connection):
        await connection.execute("SET TIME ZONE 'UTC'")
        await connection.commit()

    async def raw_connection(self):
        await self._pool.open()
        return self._pool.connection()

    @asynccontextmanager
    async def connection(self):
        await self._pool.open()
        async with self._pool.connection() as connection:
            yield connection

    async def close(self):
        await self._pool.close()

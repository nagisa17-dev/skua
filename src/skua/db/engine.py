"""Connection setup, PRAGMAs, migration runner and the transaction contextmanager."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

from skua.errors import SkuaError
from skua.util import utc_now_iso

if TYPE_CHECKING:
    from skua.config import Config

MIGRATIONS_DIR = Path(__file__).parent / "migrations"

_PRAGMAS = (
    "PRAGMA journal_mode=WAL",
    "PRAGMA foreign_keys=ON",
    "PRAGMA busy_timeout=5000",
    "PRAGMA synchronous=NORMAL",
)

_MIGRATIONS_TABLE = (
    "CREATE TABLE IF NOT EXISTS schema_migrations ("
    " version TEXT PRIMARY KEY, applied_at TEXT NOT NULL)"
)

DATA_SUBDIRS = (
    "generated",
    "qc_pass",
    "rejected",
    "exported",
    "published",
    ".cache/thumbs",
    "logs",
)


def connect(db_path: Path, *, check_same_thread: bool = True) -> sqlite3.Connection:
    """Open (creating if needed) the pipeline database with migrations applied.

    `check_same_thread=False` is for exactly one shape: a connection that is opened,
    used, and closed strictly *serially* (never concurrently) but where the caller
    cannot guarantee the open and the close happen to run on the same OS thread --
    e.g. FastAPI's sync-generator `Depends` dependencies. Starlette wraps such a
    dependency with `contextmanager_in_threadpool`, which runs the generator's
    `__enter__` (up to `yield`) and `__exit__` (past `yield`, i.e. `get_repo`'s
    `finally: conn.close()`) as two independent `run_in_threadpool` calls; anyio's
    worker pool does not promise those two calls land on the same thread, so a
    request-scoped connection opened with the sqlite3 default (`check_same_thread=
    True`) can raise `sqlite3.ProgrammingError` out of its own cleanup on a
    perfectly ordinary request -- this is exactly what crashed
    `skua.playground.app`'s `get_repo` in production. Passing `False` here does not
    make the connection safe for genuine *concurrent* multi-thread use (sqlite3
    itself is not, without an external lock); it only lifts sqlite3's same-thread
    bookkeeping for the strictly-serial open/use/close shape above. Callers whose
    connection really is used from one thread for its whole lifetime (the default,
    and still the right choice everywhere else in this codebase) should leave this
    at its default.
    """
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, isolation_level=None, check_same_thread=check_same_thread)
    conn.row_factory = sqlite3.Row
    for pragma in _PRAGMAS:
        conn.execute(pragma)
    run_migrations(conn)
    return conn


@contextmanager
def tx(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """BEGIN IMMEDIATE / COMMIT / ROLLBACK.

    Re-entrant: if a transaction is already open the block is a no-op wrapper so that
    repo methods compose (e.g. `transition` called from inside a larger unit of work).
    """
    if conn.in_transaction:
        yield conn
        return
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield conn
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise
    else:
        if conn.in_transaction:
            conn.execute("COMMIT")


def applied_migrations(conn: sqlite3.Connection) -> list[str]:
    """Versions already applied, in application order."""
    conn.execute(_MIGRATIONS_TABLE)
    rows = conn.execute("SELECT version FROM schema_migrations ORDER BY version").fetchall()
    return [row["version"] for row in rows]


def _split_statements(sql: str) -> list[str]:
    """Split a migration file's SQL into individual statements on ';'.

    Our migration SQL has no procedural bodies (no triggers, no `BEGIN ... END` blocks,
    no semicolons embedded in string literals), so a plain split is safe and lets us
    replace `executescript` (which implicitly commits any pending transaction before
    running, defeating the atomicity of `tx()`) with individual `conn.execute()` calls
    inside one explicit transaction.
    """
    statements: list[str] = []
    for chunk in sql.split(";"):
        stmt = chunk.strip()
        if not stmt:
            continue
        code_lines = [
            line for line in stmt.splitlines() if line.strip() and not line.strip().startswith("--")
        ]
        if not code_lines:
            continue
        statements.append(stmt)
    return statements


def run_migrations(conn: sqlite3.Connection) -> list[str]:
    """Apply every *.sql in migrations/ not yet recorded. Returns newly applied versions.

    Each migration file's statements plus the `schema_migrations` bookkeeping row are
    executed inside a single explicit transaction (`tx()`), so a failing statement rolls
    back the entire migration -- never leaving partial DDL committed without a matching
    `schema_migrations` record. (`conn.executescript` was used previously, but it
    implicitly commits any pending transaction before running and does not itself wrap
    the script's statements in a transaction, so a failure partway through a script left
    the already-applied DDL committed with no record of it -- see task 22 ride-along.)

    `foreign_keys` is turned OFF for the duration of each file's transaction and back
    ON immediately after (SQLite's documented procedure for schema changes -- see
    "Making Other Kinds Of Table Schema Changes" in the SQLite docs). This matters for
    table-rebuild migrations like 0005 (`CREATE ... _new` / copy / `DROP TABLE` /
    `RENAME`): with `foreign_keys=ON`, `DROP TABLE` on a table that is the parent of
    an `ON DELETE CASCADE` child (e.g. `images` <- `qc_results`, `image_events`)
    cascades and silently deletes the child rows *at drop time*, before the replacement
    table even exists to be copied back into -- verified empirically against this
    schema, not just from the docs. Toggling the pragma inside `tx()` itself would be a
    no-op (`PRAGMA foreign_keys` only takes effect with no transaction open), so it has
    to wrap the transaction from outside. A `PRAGMA foreign_key_check` runs just before
    commit as a safety net: any migration (rebuild or otherwise) that left a dangling
    reference during the FK-off window fails loudly instead of shipping a silently
    inconsistent DB.
    """
    if not MIGRATIONS_DIR.is_dir():
        raise SkuaError(f"migrations directory missing: {MIGRATIONS_DIR}")
    already = set(applied_migrations(conn))
    newly: list[str] = []
    for path in sorted(MIGRATIONS_DIR.glob("*.sql")):
        version = path.stem
        if version in already:
            continue
        sql = path.read_text(encoding="utf-8")
        statements = _split_statements(sql)
        conn.execute("PRAGMA foreign_keys=OFF")
        try:
            with tx(conn):
                for statement in statements:
                    conn.execute(statement)
                violations = conn.execute("PRAGMA foreign_key_check").fetchall()
                if violations:
                    raise SkuaError(f"migration {version} left dangling foreign keys: {violations}")
                conn.execute(
                    "INSERT INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                    (version, utc_now_iso()),
                )
        finally:
            conn.execute("PRAGMA foreign_keys=ON")
        newly.append(version)
    return newly


def init_data_root(cfg: Config) -> list[Path]:
    """Create the runtime directory tree. Idempotent."""
    root = Path(cfg.paths.data_root)
    created: list[Path] = []
    for name in DATA_SUBDIRS:
        path = root / name
        path.mkdir(parents=True, exist_ok=True)
        created.append(path)
    return created

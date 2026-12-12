from __future__ import annotations

import sqlite3
import threading

import pytest

from skua.db.engine import applied_migrations, connect, tx


def test_connect_creates_file_and_parent_dirs(db_path, conn):
    assert db_path.exists()
    assert conn.row_factory is sqlite3.Row


def test_pragmas_are_effective(conn):
    assert conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
    assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == 5000
    assert conn.execute("PRAGMA synchronous").fetchone()[0] == 1  # NORMAL


def test_all_tables_and_indexes_exist(conn):
    names = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"batches", "images", "qc_results", "image_events", "schema_migrations"} <= names
    indexes = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='index'")}
    assert {
        "uq_batches_spec_hash",
        "idx_images_status",
        "idx_images_batch_status",
        "idx_images_char_created",
        "idx_images_phash",
        "uq_images_sha256",
        "idx_qc_image",
        "idx_qc_check",
        "idx_events_image",
    } <= indexes


def test_migrations_are_idempotent(db_path):
    first = connect(db_path)
    applied = applied_migrations(first)
    first.close()
    second = connect(db_path)
    expected = [
        "0001_init",
        "0002_claim_token",
        "0003_favorite",
        "0004_excluded",
        "0005_cancelled_status",
    ]
    assert applied_migrations(second) == applied == expected
    second.close()


def test_foreign_keys_are_enforced(conn):
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO image_events (id, image_id, to_status, actor, created_at)"
            " VALUES ('e1', 'ghost', 'planned', 'test', '2026-01-01T00:00:00.000000Z')"
        )


def test_tx_commits_on_success(conn):
    with tx(conn):
        conn.execute(
            "INSERT INTO batches (id, name, spec_json, spec_hash, workflow_template,"
            " planned_count, created_at, updated_at)"
            " VALUES ('b1','n','{}','h','sdxl_txt2img',0,'t','t')"
        )
    assert conn.execute("SELECT COUNT(*) FROM batches").fetchone()[0] == 1


def test_tx_rolls_back_on_exception(conn):
    with pytest.raises(RuntimeError), tx(conn):
        conn.execute(
            "INSERT INTO batches (id, name, spec_json, spec_hash, workflow_template,"
            " planned_count, created_at, updated_at)"
            " VALUES ('b2','n','{}','h2','sdxl_txt2img',0,'t','t')"
        )
        raise RuntimeError("boom")
    assert conn.execute("SELECT COUNT(*) FROM batches").fetchone()[0] == 0
    assert not conn.in_transaction


def test_tx_is_reentrant_noop(conn):
    with tx(conn):
        with tx(conn):
            conn.execute(
                "INSERT INTO batches (id, name, spec_json, spec_hash, workflow_template,"
                " planned_count, created_at, updated_at)"
                " VALUES ('b3','n','{}','h3','sdxl_txt2img',0,'t','t')"
            )
        assert conn.in_transaction  # inner block must not have committed
    assert conn.execute("SELECT COUNT(*) FROM batches").fetchone()[0] == 1


def test_migration_failure_leaves_no_partial_ddl_or_migration_record(tmp_path, monkeypatch):
    """Ride-along (task 22): a failing statement partway through a migration file must
    not leave earlier DDL from that same file committed, and must not record the
    migration as applied. `executescript` implicitly commits any pending transaction
    before it runs, which used to defeat `tx()`'s atomicity -- see `run_migrations`."""
    from skua.db import engine

    migrations_dir = tmp_path / "migrations"
    migrations_dir.mkdir()
    (migrations_dir / "0001_init.sql").write_text(
        "CREATE TABLE t_ok (id TEXT PRIMARY KEY);\n"
        "CREATE TABLE t_bad (id TEXT PRIMARY KEY, id TEXT);\n",  # duplicate column: invalid
        encoding="utf-8",
    )
    monkeypatch.setattr(engine, "MIGRATIONS_DIR", migrations_dir)

    db_file = tmp_path / "db" / "skua.db"
    db_file.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_file, isolation_level=None)
    conn.row_factory = sqlite3.Row
    for pragma in engine._PRAGMAS:
        conn.execute(pragma)

    with pytest.raises(sqlite3.OperationalError):
        engine.run_migrations(conn)

    tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert "t_ok" not in tables, "earlier DDL from the failed migration file must not persist"
    assert "t_bad" not in tables
    assert engine.applied_migrations(conn) == []
    conn.close()

    # Fixing the file and re-running succeeds, applying + recording it atomically.
    (migrations_dir / "0001_init.sql").write_text(
        "CREATE TABLE t_ok (id TEXT PRIMARY KEY);\nCREATE TABLE t_fixed (id TEXT PRIMARY KEY);\n",
        encoding="utf-8",
    )
    conn2 = sqlite3.connect(db_file, isolation_level=None)
    conn2.row_factory = sqlite3.Row
    for pragma in engine._PRAGMAS:
        conn2.execute(pragma)

    newly = engine.run_migrations(conn2)
    assert newly == ["0001_init"]
    tables2 = {row[0] for row in conn2.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"t_ok", "t_fixed"} <= tables2
    assert engine.applied_migrations(conn2) == ["0001_init"]
    conn2.close()


def test_connect_default_forbids_a_cross_thread_close(db_path):
    """Baseline: sqlite3's own default (`check_same_thread=True`) is what made the
    playground outage crash real -- a connection opened on one thread and closed on
    another raises `ProgrammingError`. Pinned here so the contrast with the
    `check_same_thread=False` case below is a deliberate, visible choice, not an
    accident of whatever sqlite3 happens to default to."""
    conn = connect(db_path)
    errors: list[BaseException] = []

    def _close() -> None:
        try:
            conn.close()
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=_close)
    thread.start()
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert len(errors) == 1
    assert isinstance(errors[0], sqlite3.ProgrammingError)


def test_connect_check_same_thread_false_survives_a_cross_thread_close(db_path):
    """The actual outage crash: FastAPI's sync-generator `Depends` machinery
    (`starlette.concurrency.contextmanager_in_threadpool`) runs a dependency's
    `__enter__` (up to `yield`) and `__exit__` (past `yield`) each via its own
    `run_in_threadpool` call, and anyio's worker pool does not guarantee those two
    calls land on the same OS thread -- so `get_repo`'s `finally: conn.close()` can
    execute on a different thread than `connect()` did. This reproduces that exact
    open-on-one-thread / close-on-another shape directly against `connect()` (a true
    FastAPI-scheduling repro is inherently non-deterministic -- see
    tests/unit/test_playground.py's construction-pattern test for how the app itself
    is pinned) and asserts the fix (`check_same_thread=False`) tolerates it."""
    conn = connect(db_path, check_same_thread=False)
    errors: list[BaseException] = []

    def _close() -> None:
        try:
            conn.close()
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=_close)
    thread.start()
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert errors == []


def test_migration_0005_rebuild_preserves_data_and_matches_a_fresh_schema(tmp_path, monkeypatch):
    """0005 is a SQLite table-rebuild (new `status` CHECK, same columns) rather than a
    plain `ALTER TABLE ADD COLUMN` like 0002-0004 -- the highest-risk kind of
    migration this codebase has, since it drops and recreates `images` itself. Two
    things must hold: a DB that already has real rows under the *old* CHECK migrates
    forward without losing or corrupting them, and the result is byte-for-byte the
    same shape a brand new DB gets by applying every migration from scratch (no
    "legacy DBs are slightly different forever" drift)."""
    import shutil
    import sqlite3 as _sqlite3

    from skua.db import engine

    # Build a "legacy" DB stopped at 0004 by pointing the migration runner at a copy
    # of only 0001-0004 (the real files, so this tracks the real migration content).
    legacy_migrations = tmp_path / "legacy_migrations"
    legacy_migrations.mkdir()
    for name in (
        "0001_init.sql",
        "0002_claim_token.sql",
        "0003_favorite.sql",
        "0004_excluded.sql",
    ):
        shutil.copy(engine.MIGRATIONS_DIR / name, legacy_migrations / name)

    legacy_db = tmp_path / "legacy" / "skua.db"
    monkeypatch.setattr(engine, "MIGRATIONS_DIR", legacy_migrations)
    legacy_conn = engine.connect(legacy_db)
    assert engine.applied_migrations(legacy_conn) == [
        "0001_init",
        "0002_claim_token",
        "0003_favorite",
        "0004_excluded",
    ]
    now = "2026-08-28T00:00:00.000000Z"
    legacy_conn.execute(
        "INSERT INTO batches (id, name, spec_json, spec_hash, workflow_template,"
        " planned_count, created_at, updated_at) VALUES"
        " ('bch1','legacy-batch','{}','h','sdxl_txt2img',2,?,?)",
        (now, now),
    )
    legacy_conn.execute(
        "INSERT INTO images (id, batch_id, seq, status, character, model, prompt,"
        " seed, cfg, steps, sampler, width, height, favorite, excluded, claim_token,"
        " created_at, updated_at) VALUES"
        " ('img1','bch1',1,'generating','char01','m','p',1,5.0,20,'euler',512,512,"
        " 1,0,'tok-a',?,?)",
        (now, now),
    )
    legacy_conn.execute(
        "INSERT INTO images (id, batch_id, seq, status, character, model, prompt,"
        " seed, cfg, steps, sampler, width, height, created_at, updated_at) VALUES"
        " ('img2','bch1',2,'planned','char01','m','p',2,5.0,20,'euler',512,512,?,?)",
        (now, now),
    )
    legacy_conn.execute(
        "INSERT INTO qc_results (id, image_id, run_id, check_name, passed, severity,"
        " created_at) VALUES ('q1','img1','r1','sharpness',1,'info',?)",
        (now,),
    )
    legacy_conn.execute(
        "INSERT INTO image_events (id, image_id, from_status, to_status, actor,"
        " created_at) VALUES ('e1','img1','planned','generating','generate',?)",
        (now,),
    )
    legacy_conn.close()

    # Re-open the same file through the real (current) migrations dir -- this is
    # exactly what a production upgrade does: 0005 applies on top of the legacy rows.
    monkeypatch.undo()
    migrated_conn = engine.connect(legacy_db)
    assert engine.applied_migrations(migrated_conn) == [
        "0001_init",
        "0002_claim_token",
        "0003_favorite",
        "0004_excluded",
        "0005_cancelled_status",
    ]

    # Data survived the rebuild untouched.
    img1 = migrated_conn.execute("SELECT * FROM images WHERE id = 'img1'").fetchone()
    assert img1["status"] == "generating"
    assert img1["favorite"] == 1
    assert img1["claim_token"] == "tok-a"
    img2 = migrated_conn.execute("SELECT * FROM images WHERE id = 'img2'").fetchone()
    assert img2["status"] == "planned"
    assert migrated_conn.execute("SELECT COUNT(*) FROM qc_results").fetchone()[0] == 1
    assert migrated_conn.execute("SELECT COUNT(*) FROM image_events").fetchone()[0] == 1

    # The new CHECK actually admits 'cancelled' and still rejects garbage.
    migrated_conn.execute(
        "INSERT INTO images (id, batch_id, seq, status, character, model, prompt,"
        " seed, cfg, steps, sampler, width, height, created_at, updated_at) VALUES"
        " ('img3','bch1',3,'cancelled','char01','m','p',3,5.0,20,'euler',512,512,?,?)",
        (now, now),
    )
    with pytest.raises(_sqlite3.IntegrityError):
        migrated_conn.execute(
            "INSERT INTO images (id, batch_id, seq, status, character, model, prompt,"
            " seed, cfg, steps, sampler, width, height, created_at, updated_at) VALUES"
            " ('img4','bch1',4,'not_a_status','char01','m','p',4,5.0,20,'euler',512,512,?,?)",
            (now, now),
        )

    # FK cascade still works post-rebuild: deleting the batch takes images/qc/events.
    migrated_conn.execute("DELETE FROM batches WHERE id = 'bch1'")
    assert migrated_conn.execute("SELECT COUNT(*) FROM images").fetchone()[0] == 0
    assert migrated_conn.execute("SELECT COUNT(*) FROM qc_results").fetchone()[0] == 0
    assert migrated_conn.execute("SELECT COUNT(*) FROM image_events").fetchone()[0] == 0

    # Shape parity: a legacy DB migrated forward has the exact same `images` table
    # shape as a brand new DB built from every migration in one pass.
    fresh_db = tmp_path / "fresh" / "skua.db"
    fresh_conn = engine.connect(fresh_db)
    migrated_cols = [tuple(row) for row in migrated_conn.execute("PRAGMA table_info(images)")]
    fresh_cols = [tuple(row) for row in fresh_conn.execute("PRAGMA table_info(images)")]
    assert migrated_cols == fresh_cols
    fresh_conn.close()
    migrated_conn.close()


def test_schema_sql_and_migration_declare_the_same_objects():
    """Drift guard: 0001_init.sql is schema.sql minus PRAGMAs and schema_migrations."""
    import re

    from skua.db.engine import MIGRATIONS_DIR

    schema = (MIGRATIONS_DIR.parent / "schema.sql").read_text(encoding="utf-8")
    migration = (MIGRATIONS_DIR / "0001_init.sql").read_text(encoding="utf-8")
    pattern = re.compile(r"CREATE (?:UNIQUE )?(?:TABLE|INDEX)\s+(\w+)", re.IGNORECASE)
    schema_objects = set(pattern.findall(schema)) - {"schema_migrations"}
    assert set(pattern.findall(migration)) == schema_objects
    assert "PRAGMA" not in migration

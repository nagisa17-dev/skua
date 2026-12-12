from __future__ import annotations

import re
from pathlib import Path

_FORBIDDEN = [
    re.compile(r"AUTOINCREMENT", re.IGNORECASE),
    re.compile(r"INSERT\s+OR\s+REPLACE", re.IGNORECASE),
    re.compile(r"GENERATED\s+ALWAYS", re.IGNORECASE),
]


def _scan(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    hits: list[str] = []
    for pattern in _FORBIDDEN:
        for match in pattern.finditer(text):
            line_no = text.count("\n", 0, match.start()) + 1
            hits.append(f"{path}:{line_no}: forbidden pattern matched: {pattern.pattern!r}")
    return hits


def test_no_postgres_incompatible_sql_constructs():
    db_dir = Path(__file__).resolve().parents[2] / "src" / "skua" / "db"
    targets = (
        list(db_dir.glob("*.sql")) + list(db_dir.glob("migrations/*.sql")) + [db_dir / "repo.py"]
    )
    violations: list[str] = []
    for path in targets:
        if path.exists():
            violations.extend(_scan(path))
    assert not violations, "Postgres-incompatible SQL constructs found:\n" + "\n".join(violations)

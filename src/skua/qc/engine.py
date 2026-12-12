"""Run the check suite over a batch: order, short-circuit, aggregate, persist.

Parallelism is across *images*; the check chain for one image is sequential because
short-circuit ordering depends on it.  Worker threads own their `ImageContext` and
return plain data; the main thread is the single DB writer and flushes in 50-row
transactions (spec §6).
"""

from __future__ import annotations

import contextlib
import importlib
import json
import os
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from time import perf_counter
from typing import Any

from ulid import ULID

from skua.config import Config, QCConfig
from skua.db.engine import tx
from skua.db.models import Batch
from skua.db.repo import Repo
from skua.errors import IllegalTransition, SkuaError
from skua.logging import get_logger
from skua.qc.base import (
    CHECK_REGISTRY,
    Check,
    CheckOutcome,
    ImageContext,
    Severity,
    SupportsPrepare,
)
from skua.runtime import utc_now_iso
from skua.storage.base import Storage
from skua.util import json_default, sanitize_json_floats

QC_INPUT_STATES = frozenset({"generated", "qc_auto_pass", "qc_auto_fail"})
WRITE_CHUNK = 50

log = get_logger(__name__)


@dataclass(frozen=True)
class QCRunReport:
    run_id: str
    passed: int
    failed: int
    per_check_fail: dict[str, int]
    raced: int = 0


@dataclass(frozen=True)
class _ImageResult:
    image_id: str
    status: str
    outcomes: list[CheckOutcome]
    summary: dict[str, Any]
    phash: str | None


def effective_qc(batch: Batch, config: Config) -> QCConfig:
    """Current QC config with the batch's own `qc:` block deep-merged on top.

    The override is read from the spec snapshot in `batches.spec_json`, so a re-run
    honours the thresholds the batch was planned with even if skua.toml moved on.
    """
    try:
        snapshot = json.loads(batch.spec_json)
    except (TypeError, ValueError):
        return config.qc
    override = snapshot.get("spec", {}).get("qc") or {}
    return config.qc.merged_with(override)


def build_checks(qc_cfg: QCConfig) -> list[Check]:
    """Instantiate the enabled checks named in `qc_cfg.order`, in that order."""
    importlib.import_module("skua.qc.checks")  # populates CHECK_REGISTRY
    available: dict[str, Check] = {}
    for name in qc_cfg.order:
        cls = CHECK_REGISTRY.get(name)
        if cls is None:
            raise SkuaError(
                f"unknown qc check '{name}' in qc.order; known: {sorted(CHECK_REGISTRY)}"
            )
        available[name] = cls()
    return _ordered(qc_cfg, available.values())


def _check_cfg(qc_cfg: QCConfig, name: str) -> dict[str, Any]:
    entry = getattr(qc_cfg, name, None)
    return dict(entry.model_dump()) if entry is not None else {}


def _ordered(qc_cfg: QCConfig, checks: Iterable[Check]) -> list[Check]:
    by_name = {check.name: check for check in checks}
    unknown = sorted(set(by_name) - set(qc_cfg.order))
    if unknown:
        raise SkuaError(f"checks {unknown} are not listed in qc.order and would never run")
    selected: list[Check] = []
    for name in qc_cfg.order:
        check = by_name.get(name)
        if check is None:
            continue
        cfg = _check_cfg(qc_cfg, name)
        if not cfg.get("enabled", True):
            continue
        check.configure(cfg)
        selected.append(check)
    return selected


def _blocking(qc_cfg: QCConfig, name: str) -> bool:
    return bool(_check_cfg(qc_cfg, name).get("blocking", True))


def _run_checks(
    ctx: ImageContext,
    checks: Sequence[Check],
    blocking: Mapping[str, bool],
    short_circuit: bool,
) -> _ImageResult:
    outcomes: list[CheckOutcome] = []
    short_circuited_at: str | None = None

    for check in checks:
        started = perf_counter()
        try:
            outcome = check.run(ctx)
        except Exception as exc:  # a broken check must not kill the run
            outcome = CheckOutcome.failure(
                check.name, detail={"error": f"{type(exc).__name__}: {exc}"}
            )
        outcome = replace(outcome, duration_ms=int((perf_counter() - started) * 1000))
        if not outcome.passed and outcome.severity is Severity.FAIL and not blocking[check.name]:
            outcome = replace(outcome, severity=Severity.WARN)
        outcomes.append(outcome)

        if not outcome.passed and outcome.severity is Severity.FAIL and short_circuit:
            short_circuited_at = outcome.name
            break

    ctx.release()

    failed = [o.name for o in outcomes if not o.passed and o.severity is Severity.FAIL]
    warned = [o.name for o in outcomes if not o.passed and o.severity is Severity.WARN]
    summary = {
        "passed": not failed,
        "failed": failed,
        "warned": warned,
        "scores": {o.name: o.score for o in outcomes if o.score is not None},
        "detail": {o.name: o.detail for o in outcomes if o.detail},
        "short_circuited_at": short_circuited_at,
    }
    phash = next(
        (str(o.detail["phash"]) for o in outcomes if o.name == "phash" and o.detail.get("phash")),
        None,
    )
    return _ImageResult(
        image_id=ctx.meta.id,
        status="qc_auto_fail" if failed else "qc_auto_pass",
        outcomes=outcomes,
        summary=summary,
        phash=phash,
    )


def _evaluate(
    ctx: ImageContext,
    checks: Sequence[Check],
    blocking: Mapping[str, bool],
    short_circuit: bool,
) -> _ImageResult:
    """Run one image through the check chain. Never raises.

    `_run_checks` already guards each individual `check.run()` (a broken check
    becomes a failed outcome, not an aborted run). This wraps everything else in
    that path too — decoding, `ctx.release()`, summary assembly — so that one
    image's context failure (a truncated file, an OpenCV decode error surfacing
    outside a check, ...) can't propagate out of `pool.map` and discard every other
    image's already-computed results along with it. It becomes a single synthetic
    `"engine"` FAIL outcome for that image instead.
    """
    try:
        return _run_checks(ctx, checks, blocking, short_circuit)
    except Exception as exc:
        with contextlib.suppress(Exception):  # best-effort cleanup only
            ctx.release()
        detail = {"error": f"{type(exc).__name__}: {exc}"}
        outcome = CheckOutcome.failure("engine", detail=detail)
        return _ImageResult(
            image_id=ctx.meta.id,
            status="qc_auto_fail",
            outcomes=[outcome],
            summary={
                "passed": False,
                "failed": ["engine"],
                "warned": [],
                "scores": {},
                "detail": {"engine": detail},
                "short_circuited_at": None,
            },
            phash=None,
        )


def _flush(repo: Repo, run_id: str, results: Sequence[_ImageResult]) -> int:
    """Persist `qc_results` and transition each image; returns how many transitions
    were raced away.

    A row can legitimately fall out of `QC_INPUT_STATES` between the point this
    engine read it and the point this chunk commits — a reviewer verdict landing on
    a still-in-flight `qc_auto_*` row from a *previous* run, for instance. That loses
    the transition's conditional UPDATE (`IllegalTransition`), which must not abort
    the whole chunk: the `qc_results` audit rows already written for every other
    image in it are real work that must not be discarded.
    """
    now = utc_now_iso()
    raced = 0
    with tx(repo.conn):
        for result in results:
            repo.record_qc_results(result.image_id, run_id, result.outcomes)
            summary_payload = sanitize_json_floats({"run_id": run_id, **result.summary})
            try:
                qc_auto_json = json.dumps(
                    summary_payload, sort_keys=True, allow_nan=False, default=json_default
                )
            except (ValueError, TypeError):
                # A detail blob from a misbehaving check can carry something no amount
                # of sanitization fixes (a non-numpy object with no `.item()`, a
                # circular reference, ...). The `qc_results` audit rows above already
                # captured the real per-check detail; losing the summary column's copy
                # of it must not fail the whole flush chunk over one image.
                log.warning(
                    "qc_auto_json summary failed to serialize; degrading to minimal summary",
                    image_id=result.image_id,
                    run_id=run_id,
                )
                qc_auto_json = json.dumps(
                    {
                        "run_id": run_id,
                        "passed": result.summary["passed"],
                        "error": "summary_serialization_failed",
                    },
                    sort_keys=True,
                )
            fields: dict[str, Any] = {
                "qc_auto_json": qc_auto_json,
                "qc_auto_at": now,
            }
            if result.phash is not None:
                fields["phash"] = result.phash
            try:
                repo.transition(
                    result.image_id,
                    allowed_from=set(QC_INPUT_STATES),
                    to=result.status,
                    actor="qc.auto",
                    **fields,
                )
            except IllegalTransition:
                log.warning(
                    "qc transition raced by a concurrent status change",
                    image_id=result.image_id,
                    run_id=run_id,
                    to=result.status,
                )
                raced += 1
    return raced


def run_qc(
    repo: Repo,
    storage: Storage,
    batch_id: str,
    config: Config,
    checks: Sequence[Check] | None = None,
) -> QCRunReport:
    """Run every enabled check over the batch's generated images; one `run_id` per call.

    `checks` overrides the registry (tests, and future opt-in extras); it is still
    filtered and ordered by `qc.order`, because ordering is a config decision.
    """
    batch = repo.get_batch(batch_id)
    if batch is None:
        raise SkuaError(f"unknown batch {batch_id}")

    qc_cfg = effective_qc(batch, config)
    active = _ordered(qc_cfg, checks) if checks is not None else build_checks(qc_cfg)
    blocking = {check.name: _blocking(qc_cfg, check.name) for check in active}

    rows = [
        row
        for row in sorted(
            repo.images(batch_id=batch_id, status=set(QC_INPUT_STATES)), key=lambda r: r.seq
        )
        if row.file_key
    ]
    run_id = str(ULID())
    if not rows or not active:
        return QCRunReport(run_id=run_id, passed=0, failed=0, per_check_fail={}, raced=0)

    contexts = [ImageContext(row, storage, peers=rows) for row in rows]
    for check in active:
        if isinstance(check, SupportsPrepare):
            check.prepare(contexts, repo)

    workers = qc_cfg.workers if qc_cfg.workers > 0 else max(1, (os.cpu_count() or 2) // 2)
    passed = failed = raced = 0
    per_check_fail: dict[str, int] = {}
    pending: list[_ImageResult] = []

    with ThreadPoolExecutor(max_workers=min(workers, len(contexts))) as pool:
        for result in pool.map(
            lambda ctx: _evaluate(ctx, active, blocking, qc_cfg.short_circuit), contexts
        ):
            if result.status == "qc_auto_pass":
                passed += 1
            else:
                failed += 1
            for outcome in result.outcomes:
                if not outcome.passed:
                    per_check_fail[outcome.name] = per_check_fail.get(outcome.name, 0) + 1
            pending.append(result)
            if len(pending) >= WRITE_CHUNK:
                raced += _flush(repo, run_id, pending)
                pending.clear()
    if pending:
        raced += _flush(repo, run_id, pending)

    return QCRunReport(
        run_id=run_id, passed=passed, failed=failed, per_check_fail=per_check_fail, raced=raced
    )

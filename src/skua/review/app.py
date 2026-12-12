from __future__ import annotations

import dataclasses
import io
import json
import mimetypes
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from PIL import Image as PILImage
from pydantic import BaseModel, Field

from skua.config import Config
from skua.db.engine import connect
from skua.db.models import Image, QCResult
from skua.db.repo import Repo
from skua.errors import IllegalTransition
from skua.storage.base import Storage
from skua.storage.paths import thumb_key

_BASE_DIR = Path(__file__).resolve().parent
_TEMPLATES_DIR = _BASE_DIR / "templates"
_STATIC_DIR = _BASE_DIR / "static"

_VERDICT_TO_STATUS = {"pass": "qc_pass", "fix": "qc_fix", "reject": "qc_reject"}
_REVIEWABLE_FROM = {"qc_auto_pass", "qc_auto_fail"}
_VERDICT_STATUSES = frozenset(_VERDICT_TO_STATUS.values())


def _now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


class VerdictBody(BaseModel):
    verdict: Literal["pass", "fix", "reject"]
    score: int | None = Field(default=None, ge=1, le=5)
    note: str | None = None


class BulkVerdictBody(BaseModel):
    ids: list[str]
    verdict: Literal["pass", "fix", "reject"]
    score: int | None = Field(default=None, ge=1, le=5)
    note: str | None = None


def _image_to_summary(image: Image) -> dict[str, Any]:
    qc_summary = json.loads(image.qc_auto_json) if image.qc_auto_json else None
    return {
        "id": image.id,
        "seq": image.seq,
        "status": image.status,
        "character": image.character,
        "style": image.style,
        "content_grade": image.content_grade,
        "qc_score": image.qc_score,
        "qc_summary": qc_summary,
        "thumb_url": f"/media/{image.id}?size=thumb",
        "created_at": image.created_at,
    }


def _image_to_detail(image: Image, qc_results: list[QCResult]) -> dict[str, Any]:
    body = dataclasses.asdict(image)
    body["resolution"] = image.resolution
    body["loras"] = json.loads(image.lora_json)
    body["vars"] = json.loads(image.vars_json)
    body["qc_auto"] = json.loads(image.qc_auto_json) if image.qc_auto_json else None
    body["qc_results"] = [dataclasses.asdict(r) for r in qc_results]
    return body


def _find_next_unreviewed(repo: Repo, batch_id: str, current_seq: int) -> str | None:
    candidates = repo.images(batch_id=batch_id, status={"qc_auto_pass", "qc_auto_fail"})
    ahead = sorted((img for img in candidates if img.seq > current_seq), key=lambda i: i.seq)
    if ahead:
        return ahead[0].id
    behind = sorted(candidates, key=lambda i: i.seq)
    return behind[0].id if behind else None


def create_app(db_path: Path, storage: Storage, config: Config) -> FastAPI:
    app = FastAPI(title="Skua QC Review")
    app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")
    templates = Jinja2Templates(directory=str(_TEMPLATES_DIR))

    def get_repo() -> Iterator[Repo]:
        # `check_same_thread=False`: same shared cause as the playground app's
        # `get_repo` (see its comment and skua/db/engine.py's `connect` docstring) --
        # Starlette can run this generator's pre-`yield` `connect()` and post-`yield`
        # `finally: conn.close()` on different OS threads, which raises
        # `sqlite3.ProgrammingError` out of an ordinary request otherwise. Still only
        # ever used serially within one request, never concurrently.
        conn = connect(db_path, check_same_thread=False)
        try:
            yield Repo(conn)
        finally:
            conn.close()

    @app.exception_handler(IllegalTransition)
    def _illegal_transition_handler(_request: Request, exc: IllegalTransition) -> JSONResponse:
        error = f"illegal transition for {exc.image_id} to {exc.to}"
        return JSONResponse(status_code=409, content={"ok": False, "error": error})

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/review")
    def review_shell(request: Request, batch: str = "") -> Response:
        return templates.TemplateResponse(
            request,
            "review.html",
            {
                "batch_id": batch,
                "default_score": config.review.default_score,
                "page_size": config.review.page_size,
                "thumb_size": config.review.thumb_size,
            },
        )

    @app.get("/api/images")
    def list_images(
        batch: str | None = None,
        status: str | None = None,
        character: str | None = None,
        limit: int | None = None,
        offset: int = 0,
        repo: Repo = Depends(get_repo),
    ) -> list[dict[str, Any]]:
        images = repo.images(
            batch_id=batch, status=status, character=character, limit=limit, offset=offset
        )
        return [_image_to_summary(img) for img in images]

    @app.get("/api/images/{image_id}")
    def image_detail(image_id: str, repo: Repo = Depends(get_repo)) -> dict[str, Any]:
        image = repo.get_image(image_id)
        if image is None:
            raise HTTPException(status_code=404, detail="image not found")
        qc_results = repo.list_qc_results(image_id)
        return _image_to_detail(image, qc_results)

    @app.get("/media/{image_id}")
    def media(
        image_id: str,
        size: Literal["thumb", "full"] = "full",
        repo: Repo = Depends(get_repo),
    ) -> Response:
        image = repo.get_image(image_id)
        if image is None or image.file_key is None:
            raise HTTPException(status_code=404, detail="image not found")
        if size == "full":
            data = storage.read(image.file_key)
            content_type = mimetypes.guess_type(image.file_key)[0] or "application/octet-stream"
            return Response(content=data, media_type=content_type)
        key = thumb_key(image_id, config.review.thumb_size)
        if not storage.exists(key):
            source = storage.read(image.file_key)
            pil_img = PILImage.open(io.BytesIO(source)).convert("RGB")
            thumb_size = config.review.thumb_size
            pil_img.thumbnail((thumb_size, thumb_size), PILImage.Resampling.LANCZOS)
            buf = io.BytesIO()
            pil_img.save(buf, format="WEBP", quality=85)
            storage.write(key, buf.getvalue(), content_type="image/webp", overwrite=True)
        data = storage.read(key)
        return Response(content=data, media_type="image/webp")

    @app.post("/api/images/{image_id}/verdict")
    def submit_verdict(
        image_id: str, body: VerdictBody, repo: Repo = Depends(get_repo)
    ) -> dict[str, Any]:
        image = repo.get_image(image_id)
        if image is None:
            raise HTTPException(status_code=404, detail="image not found")
        to_status = _VERDICT_TO_STATUS[body.verdict]
        repo.transition(
            image_id,
            allowed_from=_REVIEWABLE_FROM,
            to=to_status,
            actor="qc.review",
            qc_score=body.score,
            qc_note=body.note,
            reviewed_at=_now_iso(),
        )
        next_id = _find_next_unreviewed(repo, image.batch_id, image.seq)
        return {"ok": True, "next_id": next_id}

    @app.post("/api/verdicts/bulk")
    def bulk_verdicts(
        body: BulkVerdictBody, repo: Repo = Depends(get_repo)
    ) -> dict[str, list[dict[str, Any]]]:
        to_status = _VERDICT_TO_STATUS[body.verdict]
        results: list[dict[str, Any]] = []
        for image_id in body.ids:
            try:
                repo.transition(
                    image_id,
                    allowed_from=_REVIEWABLE_FROM,
                    to=to_status,
                    actor="qc.review",
                    qc_score=body.score,
                    qc_note=body.note,
                    reviewed_at=_now_iso(),
                )
                results.append({"id": image_id, "ok": True, "error": None})
            except IllegalTransition as exc:
                error = f"illegal transition to {exc.to}"
                results.append({"id": image_id, "ok": False, "error": error})
        return {"results": results}

    @app.post("/api/images/{image_id}/undo")
    def undo(image_id: str, repo: Repo = Depends(get_repo)) -> dict[str, Any]:
        image = repo.get_image(image_id)
        if image is None:
            raise HTTPException(status_code=404, detail="image not found")
        if image.status not in _VERDICT_STATUSES:
            raise HTTPException(
                status_code=409,
                detail=f"cannot undo from status {image.status!r}: no active human verdict",
            )
        event = repo.last_human_event(image_id)
        if event is None or event.from_status is None:
            raise HTTPException(status_code=400, detail="no human event to undo")
        repo.transition(
            image_id,
            allowed_from={image.status},
            to=event.from_status,
            actor="qc.review.undo",
            reason="undo",
            qc_score=None,
            qc_note=None,
            reviewed_at=None,
        )
        return {"ok": True, "status": event.from_status}

    @app.get("/api/stats")
    def stats(batch: str | None = None, repo: Repo = Depends(get_repo)) -> dict[str, int]:
        return repo.counts_by_status(batch)

    return app

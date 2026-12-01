"""Workspace diagnostics and privacy-preserving support bundle API."""
from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, Field

from axiom.core.diagnostics import create_support_bundle, diagnose_workspace
from axiom.core.workspace_context import active_workspace_root
from axiom.core.roadmap import audit_roadmap
from axiom.core.runtime_traces import clear_runtime_traces, list_runtime_traces
from axiom.core import updater
from axiom.version import __version__

router = APIRouter(prefix="/api/diagnostics", tags=["diagnostics"])


@router.get("/workspace")
def workspace_diagnostics() -> dict:
    """Run read-only workspace checks without returning config values."""
    try:
        return diagnose_workspace(cwd=active_workspace_root())
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="Workspace diagnostics could not be completed safely.") from exc


@router.get("/support-bundle")
def download_support_bundle() -> Response:
    """Download a support archive containing only privacy-safe metadata."""
    try:
        content = create_support_bundle(active_workspace_root())
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="The support bundle could not be generated safely.") from exc
    return Response(
        content=content,
        media_type="application/zip",
        headers={
            "Content-Disposition": 'attachment; filename="axiom-support-bundle.zip"',
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
        },
    )


@router.get("/roadmap")
def roadmap_audit() -> dict:
    """Return the scoped-roadmap statuses from the discovered source workspace.

    Deliberately do not accept a path parameter here: an HTTP caller must not
    turn this convenience endpoint into an arbitrary local-file reader. The CLI
    audit supports an explicit path for a user-invoked local command.
    """
    try:
        return audit_roadmap()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="ROADMAP.md was not found in the current workspace or source checkout.") from exc
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="ROADMAP.md could not be audited safely.") from exc


class UpdateApplyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    channel: Literal["beta", "stable"] | None = None
    confirm: bool = Field(default=False, strict=True)


@router.get("/update")
def software_update_status(
    channel: Literal["beta", "stable"] | None = Query(default=None),
) -> dict:
    """Check published updates for the detected installer channel."""
    try:
        return updater.get_update_status(__version__, channel=channel)
    except (updater.UpdateError, ValueError) as exc:
        raise HTTPException(status_code=502, detail="AXIOM release metadata could not be checked safely.") from exc


@router.post("/update")
def apply_software_update(request: UpdateApplyRequest) -> dict:
    """Install a published update only after an explicit GUI/API confirmation."""
    if request.confirm is not True:
        raise HTTPException(status_code=400, detail="Explicit update confirmation is required.")
    try:
        status = updater.get_update_status(__version__, channel=request.channel)
    except (updater.UpdateError, ValueError) as exc:
        raise HTTPException(status_code=502, detail="AXIOM release metadata could not be checked safely.") from exc
    if status.get("latest_version") is None or not status.get("update_available"):
        raise HTTPException(status_code=409, detail="No update is currently available on this channel.")
    if not status.get("installation", {}).get("update_supported"):
        raise HTTPException(
            status_code=409,
            detail=status.get("update_note") or "This installation method does not support automatic updates.",
        )
    try:
        installation = updater.detect_installation()
        result = updater.download_and_install_for_installation(
            status["latest_version"], installation, release_channel=status["channel"]
        )
    except updater.UpdateError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    return {
        "status": "scheduled" if result.get("activation") == "scheduled_after_process_exit" else "installed",
        "channel": status["channel"],
        "previous_version": __version__,
        "target_version": result["installed_version"],
        "installation": status["installation"],
        "result": result,
    }


@router.get("/runtime-traces")
def runtime_trace_list(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0, le=200),
    search: str = Query(default="", max_length=120),
) -> dict:
    """Return a bounded, searchable metadata-only page of local inference requests."""
    try:
        return list_runtime_traces(limit, offset, search)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.delete("/runtime-traces")
def runtime_trace_clear() -> dict:
    """Clear the in-memory runtime trace buffer."""
    return clear_runtime_traces()

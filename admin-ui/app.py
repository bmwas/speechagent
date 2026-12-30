"""Admin UI: download every retained Loki line as .ndjson.txt, or purge them all."""

from __future__ import annotations

import json
import logging
import os
import tempfile
import time
from pathlib import Path
from typing import Dict, Iterator

import httpx
from fastapi import FastAPI
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from starlette.background import BackgroundTask

from loki_export import (
    LOKI_EXPORT_LOOKBACK_NS,
    LOKI_EXPORT_PAGE,
    LOKI_EXPORT_SLICE_NS,
    encode_export_line,
    export_completeness_record,
    httpx_loki_fetch,
    httpx_loki_purge,
    iter_loki_export_records,
    write_export_zip,
)

LOG = logging.getLogger("admin-ui")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)

_LOKI_URL = (os.environ.get("LOKI_URL") or "http://loki:3100").strip()
_DASHBOARD = Path(__file__).resolve().parent / "templates" / "dashboard.html"

app = FastAPI(title="speechagent Admin", description="Loki log export")


def _sa_trace(event: str, **fields: object) -> None:
    try:
        payload = {"ts": time.time(), "agent": "admin-ui", "event": event}
        payload.update(fields)
        print("SA_TRACE " + json.dumps(payload, separators=(",", ":"), default=str), flush=True)
    except Exception:
        pass


def _export_window() -> tuple[int, int]:
    now_ns = int(time.time() * 1_000_000_000)
    start_ns = max(0, now_ns - LOKI_EXPORT_LOOKBACK_NS)
    return start_ns, now_ns


def _unlink(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


@app.get("/health")
def health() -> dict:
    return {"ok": True, "loki_url": _LOKI_URL}


@app.get("/")
def dashboard() -> HTMLResponse:
    return HTMLResponse(_DASHBOARD.read_text(encoding="utf-8"))


@app.get("/api/logs/export")
def api_logs_export() -> StreamingResponse:
    """Stream all retained Loki lines as text/plain .ndjson.txt."""
    start_ns, end_ns = _export_window()
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    filename = f"loki-debug-{stamp}.ndjson.txt"
    _sa_trace("admin.export.loki", phase="start", start_ns=start_ns, end_ns=end_ns)

    def generate() -> Iterator[str]:
        stats: Dict[str, int] = {"slices": 0, "lines": 0}
        LOG.info("loki export start start_ns=%s end_ns=%s", start_ns, end_ns)
        client = httpx.Client(timeout=30.0)
        try:
            fetch = httpx_loki_fetch(_LOKI_URL, client=client)
            for rec in iter_loki_export_records(
                fetch,
                start_ns=start_ns,
                end_ns=end_ns,
                slice_ns=LOKI_EXPORT_SLICE_NS,
                page_limit=LOKI_EXPORT_PAGE,
                stats=stats,
            ):
                yield encode_export_line(rec)
            yield encode_export_line(export_completeness_record(stats))
        finally:
            try:
                client.close()
            except Exception:
                pass
            LOG.info(
                "loki export finish lines=%s slices=%s errors=%s",
                stats.get("lines", 0),
                stats.get("slices", 0),
                stats.get("errors", 0),
            )
            trailer = export_completeness_record(stats)
            _sa_trace(
                "admin.export.loki",
                phase="finish",
                outcome=str(trailer.get("outcome") or ""),
                complete=int(bool(trailer.get("complete"))),
                lines=int(stats.get("lines") or 0),
                slices=int(stats.get("slices") or 0),
                errors=int(stats.get("errors") or 0),
                truncated=int(stats.get("truncated") or 0),
            )

    return StreamingResponse(
        generate(),
        media_type="text/plain; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Cache-Control": "no-store",
        },
    )


@app.get("/api/logs/export-zip")
def api_logs_export_zip() -> FileResponse:
    """Zip of the same Loki export, inner files at most 9.99 MB."""
    start_ns, end_ns = _export_window()
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    filename = f"loki-debug-{stamp}.zip"
    fd, path = tempfile.mkstemp(prefix=f"loki-debug-{stamp}-", suffix=".zip")
    os.close(fd)
    stats: Dict[str, int] = {
        "slices": 0,
        "lines": 0,
        "parts": 0,
        "bytes": 0,
        "oversized": 0,
        "capped": 0,
    }
    _sa_trace("admin.export.loki.zip", phase="start", start_ns=start_ns, end_ns=end_ns)
    LOG.info("loki export-zip start start_ns=%s end_ns=%s", start_ns, end_ns)
    client = httpx.Client(timeout=30.0)
    try:
        fetch = httpx_loki_fetch(_LOKI_URL, client=client)

        def records() -> Iterator[dict]:
            for rec in iter_loki_export_records(
                fetch,
                start_ns=start_ns,
                end_ns=end_ns,
                slice_ns=LOKI_EXPORT_SLICE_NS,
                page_limit=LOKI_EXPORT_PAGE,
                stats=stats,
            ):
                yield rec
            yield export_completeness_record(stats)

        write_export_zip(path, records(), stamp=stamp, stats=stats)
    except Exception:
        _unlink(path)
        raise
    finally:
        try:
            client.close()
        except Exception:
            pass
        LOG.info(
            "loki export-zip finish lines=%s slices=%s parts=%s bytes=%s",
            stats.get("lines", 0),
            stats.get("slices", 0),
            stats.get("parts", 0),
            stats.get("bytes", 0),
        )
        trailer = export_completeness_record(stats)
        _sa_trace(
            "admin.export.loki.zip",
            phase="finish",
            outcome=str(trailer.get("outcome") or ""),
            complete=int(bool(trailer.get("complete"))),
            lines=int(stats.get("lines") or 0),
            slices=int(stats.get("slices") or 0),
            errors=int(stats.get("errors") or 0),
            truncated=int(stats.get("truncated") or 0),
            parts=int(stats.get("parts") or 0),
            bytes=int(stats.get("bytes") or 0),
            oversized=int(stats.get("oversized") or 0),
            capped=int(stats.get("capped") or 0),
        )

    return FileResponse(
        path,
        media_type="application/zip",
        filename=filename,
        background=BackgroundTask(_unlink, path),
        headers={"Cache-Control": "no-store"},
    )


@app.post("/api/logs/purge")
def api_logs_purge() -> JSONResponse:
    """Delete every Loki line the export would download. All of them."""
    end_s = int(time.time())
    start_s = max(0, end_s - LOKI_EXPORT_LOOKBACK_NS // 1_000_000_000)
    if start_s >= end_s:
        start_s = max(0, end_s - 1)
    _sa_trace("admin.purge.loki", phase="start", start_s=start_s, end_s=end_s)
    LOG.info("loki purge start start_s=%s end_s=%s", start_s, end_s)
    client = httpx.Client(timeout=30.0)
    try:
        info, err = httpx_loki_purge(_LOKI_URL, start_s=start_s, end_s=end_s, client=client)
    finally:
        try:
            client.close()
        except Exception:
            pass
    if err:
        LOG.warning("loki purge fail %s", err)
        _sa_trace("admin.purge.loki", phase="finish", ok=0, error=err)
        return JSONResponse({"ok": False, "error": err}, status_code=502)
    assert info is not None
    LOG.info("loki purge ok query=%s start_s=%s end_s=%s", info.get("query"), info.get("start_s"), info.get("end_s"))
    _sa_trace(
        "admin.purge.loki",
        phase="finish",
        ok=1,
        query=str(info.get("query") or ""),
        start_s=int(info.get("start_s") or 0),
        end_s=int(info.get("end_s") or 0),
        status=int(info.get("status") or 0),
    )
    return JSONResponse({"ok": True, **info}, headers={"Cache-Control": "no-store"})

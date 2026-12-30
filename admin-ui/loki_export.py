"""Page Loki lines for the admin export download.

Loki refuses more than max_entries_limit_per_query per query_range.
Newest 1h slice first. A full page is kept (newest `limit` lines); the
next query ends at that page's oldest timestamp, exclusive. A page
whose cursor cannot move (every line shares the oldest timestamp) is
written plus one truncated record. A timeout bisects then records a
gap; a 400 past lookback stops.

Admin-ui only. Does not run on the live agent turn.
"""

from __future__ import annotations

import json
import os
import zipfile
from collections import deque
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

_DEFAULT_EXPORT_QUERY = '{compose_project="speechagent"}'
LOKI_EXPORT_QUERY = os.environ.get("LOKI_EXPORT_QUERY", "").strip() or _DEFAULT_EXPORT_QUERY
# Drive text reader refuses .ndjson (octet-stream) and .json
# (application/json). .ndjson.txt is text/plain and still names the format.
LOKI_EXPORT_PART_EXT = "ndjson.txt"
LOKI_EXPORT_LOOKBACK_NS = 24 * 3600 * 1_000_000_000
LOKI_EXPORT_SLICE_NS = 3600 * 1_000_000_000
LOKI_EXPORT_PAGE = 5000
# Eight timeout splits of a 1h slice land at ~14 s. Below that a timeout
# is a gap, not another query.
LOKI_EXPORT_TIMEOUT_FLOOR_NS = 14 * 1_000_000_000
LOKI_EXPORT_TIMEOUT_GAPS_MAX = 32
VISIT_PAD_NS = 60 * 1_000_000_000
# 9.99 MB decimal. Split export parts stay under a 10 MB upload cap.
LOKI_EXPORT_PART_MAX_BYTES = 9_990_000
# Stop adding zip entries once raw NDJSON would pass 2 GiB.
LOKI_EXPORT_ZIP_RAW_CAP = 2 * 1024 * 1024 * 1024

FetchFn = Callable[[int, int, int], Tuple[Optional[dict], Optional[str]]]


def parse_loki_result(payload: Any) -> List[dict]:
    rows: List[dict] = []
    result = ((payload or {}).get("data") or {}).get("result") or []
    if not isinstance(result, list):
        return rows
    for stream in result:
        if not isinstance(stream, dict):
            continue
        labels = stream.get("stream") or {}
        if not isinstance(labels, dict):
            labels = {}
        for val in stream.get("values") or []:
            if not isinstance(val, (list, tuple)) or len(val) != 2:
                continue
            rows.append(
                {
                    "ts_ns": str(val[0]),
                    "labels": labels,
                    "line": str(val[1]),
                }
            )
    rows.sort(key=_row_ts)
    return rows


def _row_ts(row: dict) -> int:
    raw = str(row.get("ts_ns") or "0")
    try:
        return int(raw)
    except ValueError:
        return 0


def _error_record(message: str, start_ns: int, end_ns: int, **extra: Any) -> dict:
    rec: Dict[str, Any] = {
        "error": message,
        "start_ns": start_ns,
        "end_ns": end_ns,
    }
    rec.update(extra)
    return rec


def _is_fatal_loki_error(err: str) -> bool:
    text = str(err or "").lower()
    return "400" in text and "past lookback" in text


def _is_timeout_loki_error(err: str) -> bool:
    text = str(err or "").lower()
    return "timed out" in text or "timeout" in text


def _push_halves(pending: deque[Tuple[int, int]], a: int, b: int) -> bool:
    mid = a + (b - a) // 2
    if mid <= a or mid >= b:
        return False
    pending.appendleft((mid, b))
    pending.appendleft((a, mid))
    return True


def visit_bounds(
    *,
    now_ns: int,
    start_ns: int,
    end_ns: int,
    lookback_ns: int = LOKI_EXPORT_LOOKBACK_NS,
    pad_ns: int = VISIT_PAD_NS,
) -> Tuple[int, int]:
    """Pad a window by ±pad_ns and clamp to [now - lookback, now]."""
    a = int(start_ns) - int(pad_ns)
    b = int(end_ns) + int(pad_ns)
    floor = max(0, int(now_ns) - int(lookback_ns))
    a = max(a, floor)
    b = min(b, int(now_ns))
    return a, b


def iter_loki_export_records(
    fetch: FetchFn,
    *,
    start_ns: int,
    end_ns: int,
    slice_ns: int = LOKI_EXPORT_SLICE_NS,
    page_limit: int = LOKI_EXPORT_PAGE,
    stats: Optional[Dict[str, int]] = None,
    timeout_floor_ns: int = LOKI_EXPORT_TIMEOUT_FLOOR_NS,
    timeout_gaps_max: int = LOKI_EXPORT_TIMEOUT_GAPS_MAX,
) -> Iterator[dict]:
    """Yield NDJSON-ready records covering [start_ns, end_ns).

    Newest 1h slice first. `fetch(start_ns, end_ns, limit)` returns
    `(payload, error)`. A 400 past lookback yields one error and stops.
    A timeout bisects until timeout_floor_ns, then records a gap and
    continues. Other errors record a gap and continue. A full page is
    kept; the older remainder is queried with end at the page's oldest
    timestamp, exclusive, then the page is yielded so the hour stays
    time-ascending. A page that cannot advance that cursor is written
    plus truncated.

    Do not break the caller loop on a gap record — later slices still
    hold the newest data. A 400 past lookback still stops.
    """
    if stats is None:
        stats = {}
    stats.setdefault("slices", 0)
    stats.setdefault("lines", 0)
    stats.setdefault("errors", 0)
    stats.setdefault("truncated", 0)
    stats.setdefault("timeout_gaps", 0)
    if end_ns <= start_ns or slice_ns <= 0 or page_limit <= 0:
        return
    floor_ns = max(1, int(timeout_floor_ns))
    gaps_max = max(1, int(timeout_gaps_max))
    limit = int(page_limit)
    cursor = int(end_ns)
    stop = False

    def walk(a: int, b: int) -> Iterator[dict]:
        nonlocal stop
        if stop or b <= a:
            return
        stats["slices"] += 1
        payload, err = fetch(a, b, limit)
        if err:
            err_s = str(err)
            if _is_fatal_loki_error(err_s):
                stats["errors"] += 1
                yield _error_record(err_s, a, b)
                stop = True
                return
            halves: deque[Tuple[int, int]] = deque()
            if (
                _is_timeout_loki_error(err_s)
                and (b - a) > floor_ns
                and int(stats["timeout_gaps"]) < gaps_max
                and _push_halves(halves, a, b)
            ):
                older_a, older_b = halves.popleft()
                newer_a, newer_b = halves.popleft()
                yield from walk(older_a, older_b)
                if stop:
                    return
                yield from walk(newer_a, newer_b)
                return
            stats["errors"] += 1
            if _is_timeout_loki_error(err_s):
                stats["timeout_gaps"] += 1
            yield _error_record(err_s, a, b)
            return
        rows = parse_loki_result(payload)
        if len(rows) < limit:
            for row in rows:
                stats["lines"] += 1
                yield row
            return
        oldest = _row_ts(rows[0])
        newest = _row_ts(rows[-1])
        if oldest <= a or newest <= oldest:
            for row in rows:
                stats["lines"] += 1
                yield row
            stats["truncated"] += 1
            yield _error_record(
                "truncated",
                a,
                b,
                page_limit=limit,
            )
            return
        yield from walk(a, oldest)
        if stop:
            return
        for row in rows:
            stats["lines"] += 1
            yield row

    while cursor > int(start_ns) and not stop:
        slice_start = max(cursor - int(slice_ns), int(start_ns))
        yield from walk(slice_start, cursor)
        if int(stats["timeout_gaps"]) >= gaps_max:
            if slice_start > int(start_ns):
                stats["errors"] += 1
                yield _error_record("timeout_budget", int(start_ns), slice_start)
            stop = True
            break
        cursor = slice_start


def encode_export_line(record: dict) -> str:
    return json.dumps(record, separators=(",", ":"), ensure_ascii=False) + "\n"


def export_completeness_record(stats: Dict[str, int]) -> dict:
    errors = int(stats.get("errors") or 0)
    truncated = int(stats.get("truncated") or 0)
    capped = int(stats.get("capped") or 0)
    if capped:
        outcome = "capped"
    elif errors:
        outcome = "error"
    elif truncated:
        outcome = "truncated"
    elif int(stats.get("lines") or 0) == 0:
        outcome = "empty"
    else:
        outcome = "ok"
    rec: Dict[str, Any] = {
        "completeness": True,
        "complete": errors == 0 and truncated == 0 and capped == 0,
        "order": "newest_slice_first",
        "outcome": outcome,
        "lines": int(stats.get("lines") or 0),
        "slices": int(stats.get("slices") or 0),
        "errors": errors,
        "truncated": truncated,
        "timeout_gaps": int(stats.get("timeout_gaps") or 0),
    }
    if capped:
        rec["capped"] = capped
        rec["parts"] = int(stats.get("parts") or 0)
        rec["bytes"] = int(stats.get("bytes") or 0)
        if stats.get("raw_cap") is not None:
            rec["raw_cap"] = int(stats["raw_cap"])
    if stats.get("window_start_ns") is not None:
        rec["window_start_ns"] = int(stats["window_start_ns"])
    if stats.get("window_end_ns") is not None:
        rec["window_end_ns"] = int(stats["window_end_ns"])
    return rec


def split_export_filename(
    stamp: str,
    part: int,
    *,
    prefix: str = "loki-debug",
    ext: str = LOKI_EXPORT_PART_EXT,
) -> str:
    return f"{prefix}-{stamp}-part{int(part):03d}.{ext}"


def iter_export_parts(
    records: Iterator[dict],
    *,
    stamp: str,
    max_bytes: int = LOKI_EXPORT_PART_MAX_BYTES,
    prefix: str = "loki-debug",
) -> Iterator[Dict[str, Any]]:
    """Pack encoded NDJSON lines into parts of at most max_bytes.

    9.99 MB (9_990_000) is the download/upload cap. Parts split only on
    complete encode_export_line records. Concatenating body bytes in part
    order equals the single-file /api/logs/export, including the
    completeness record. A line larger than the cap is its own part with
    oversized=True because NDJSON cannot be cut mid-line.
    """
    if max_bytes <= 0:
        return
    buf = bytearray()
    part_no = 0
    oversized_current = False

    def flush() -> Optional[Dict[str, Any]]:
        nonlocal buf, part_no, oversized_current
        if not buf:
            return None
        part_no += 1
        body = bytes(buf)
        rec = {
            "part": part_no,
            "filename": split_export_filename(stamp, part_no, prefix=prefix),
            "nbytes": len(body),
            "oversized": oversized_current,
            "body": body,
        }
        buf = bytearray()
        oversized_current = False
        return rec

    for rec in records:
        line = encode_export_line(rec).encode("utf-8")
        if buf and len(buf) + len(line) > max_bytes:
            packed = flush()
            if packed is not None:
                yield packed
        if len(line) > max_bytes:
            oversized_current = True
            buf.extend(line)
            packed = flush()
            if packed is not None:
                yield packed
            continue
        buf.extend(line)
    packed = flush()
    if packed is not None:
        yield packed


def write_export_zip(
    path: str,
    records: Iterator[dict],
    *,
    stamp: str,
    max_bytes: int = LOKI_EXPORT_PART_MAX_BYTES,
    raw_cap: int = LOKI_EXPORT_ZIP_RAW_CAP,
    stats: Optional[Dict[str, int]] = None,
    prefix: str = "loki-debug",
) -> Dict[str, int]:
    """Write a zip of NDJSON parts from records.

    Inner entries are iter_export_parts, each at most 9.99 MB. If raw
    entry bytes would pass raw_cap, packing stops and one completeness
    record with outcome=capped is written as the next part.
    """
    out: Dict[str, int] = stats if stats is not None else {}
    out.setdefault("parts", 0)
    out.setdefault("bytes", 0)
    out.setdefault("oversized", 0)
    out.setdefault("capped", 0)
    raw = 0
    capped = False
    last_part = 0
    with zipfile.ZipFile(
        path,
        "w",
        zipfile.ZIP_DEFLATED,
        allowZip64=True,
        compresslevel=6,
    ) as zf:
        for part in iter_export_parts(
            records, stamp=stamp, max_bytes=max_bytes, prefix=prefix
        ):
            nbytes = int(part.get("nbytes") or 0)
            if raw_cap > 0 and raw > 0 and raw + nbytes > raw_cap:
                capped = True
                break
            zf.writestr(str(part["filename"]), part["body"])
            raw += nbytes
            last_part = int(part.get("part") or 0)
            out["parts"] += 1
            out["bytes"] += nbytes
            if part.get("oversized"):
                out["oversized"] += 1
        if capped:
            out["capped"] = 1
            out["raw_cap"] = int(raw_cap)
            rec = export_completeness_record(out)
            body = encode_export_line(rec).encode("utf-8")
            last_part += 1
            zf.writestr(
                split_export_filename(stamp, last_part, prefix=prefix),
                body,
            )
            out["parts"] += 1
            out["bytes"] += len(body)
    return out


def httpx_loki_fetch(
    loki_url: str,
    *,
    query: str = LOKI_EXPORT_QUERY,
    timeout: float = 30.0,
    client: Any = None,
) -> FetchFn:
    """Build a `fetch` that hits Loki query_range. Caller owns `client` if passed."""

    def fetch(start_ns: int, end_ns: int, limit: int) -> Tuple[Optional[dict], Optional[str]]:
        close = False
        http = client
        if http is None:
            import httpx

            http = httpx.Client(timeout=timeout)
            close = True
        try:
            resp = http.get(
                f"{loki_url.rstrip('/')}/loki/api/v1/query_range",
                params={
                    "query": query,
                    "start": str(start_ns),
                    "end": str(end_ns),
                    "limit": str(limit),
                    "direction": "backward",
                },
                headers={"X-Scope-OrgID": "fake"},
            )
        except Exception as exc:
            if close:
                try:
                    http.close()
                except Exception:
                    pass
            name = type(exc).__name__
            detail = str(exc).strip()
            if detail:
                return None, f"loki: {name}: {detail}"
            return None, f"loki: {name}"
        try:
            if resp.status_code != 200:
                return None, f"loki {resp.status_code}: {(resp.text or '')[:160]}"
            try:
                data = resp.json()
            except Exception:
                return None, "loki returned non-JSON"
            if not isinstance(data, dict):
                return None, "loki returned non-object JSON"
            return data, None
        finally:
            if close:
                try:
                    http.close()
                except Exception:
                    pass

    return fetch


_LOKI_ORG = {"X-Scope-OrgID": "fake"}


def httpx_loki_purge(
    loki_url: str,
    *,
    query: str = LOKI_EXPORT_QUERY,
    start_s: int,
    end_s: int,
    timeout: float = 30.0,
    client: Any = None,
) -> Tuple[Optional[dict], Optional[str]]:
    """POST /loki/api/v1/delete for every stream the export would download.

    start_s and end_s are Unix seconds (exactly 10 digits). 204 is success.
    A best-effort /flush first so in-memory lines are on disk for the delete.
    """

    start_param = str(int(start_s))
    end_param = str(int(end_s))
    if len(start_param) != 10 or len(end_param) != 10:
        return None, "start and end must be unix seconds"
    if int(start_param) >= int(end_param):
        return None, "start must be before end"
    close = False
    http = client
    if http is None:
        import httpx

        http = httpx.Client(timeout=timeout)
        close = True
    base = loki_url.rstrip("/")
    try:
        try:
            http.post(f"{base}/flush", headers=_LOKI_ORG)
        except Exception:
            pass
        resp = http.post(
            f"{base}/loki/api/v1/delete",
            params={"query": query, "start": start_param, "end": end_param},
            headers=_LOKI_ORG,
        )
    except Exception as exc:
        name = type(exc).__name__
        detail = str(exc).strip()
        return None, f"loki: {name}: {detail}" if detail else f"loki: {name}"
    finally:
        if close:
            try:
                http.close()
            except Exception:
                pass
    if resp.status_code not in (204, 200):
        return None, f"loki {resp.status_code}: {(resp.text or '')[:160]}"
    return {
        "query": query,
        "start_s": int(start_param),
        "end_s": int(end_param),
        "status": resp.status_code,
    }, None

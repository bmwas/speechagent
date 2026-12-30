"""Admin Loki export pages past the query cap and splits at 9.99 MB."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

_DIR = Path(__file__).resolve().parents[1]
if str(_DIR) not in sys.path:
    sys.path.insert(0, str(_DIR))

import loki_export as exp  # noqa: E402

ROOT = _DIR.parent


def _payload(pairs):
    values = [[str(ts), line] for ts, line in pairs]
    return {"data": {"result": [{"stream": {"service": "agent"}, "values": values}]}}


def _fetch_from(store):
    def fetch(start_ns, end_ns, limit):
        chosen = [(ts, line) for ts, line in store if start_ns <= ts < end_ns][-limit:]
        return _payload(chosen), None

    return fetch


def _encoded(records):
    return [exp.encode_export_line(r).encode("utf-8") for r in records]


class PagingTests(unittest.TestCase):
    def test_full_pages_inside_one_hour_split_and_keep_all(self):
        store = [(n, f"line-{n}") for n in range(12)]
        calls = []

        def fetch(start_ns, end_ns, limit):
            calls.append((start_ns, end_ns, limit))
            chosen = [(ts, line) for ts, line in store if start_ns <= ts < end_ns][-limit:]
            return _payload(chosen), None

        stats = {}
        records = list(
            exp.iter_loki_export_records(
                fetch,
                start_ns=0,
                end_ns=12,
                slice_ns=12,
                page_limit=5,
                stats=stats,
            )
        )
        lines = [r["line"] for r in records if "error" not in r]
        self.assertEqual(lines, [f"line-{n}" for n in range(12)])
        self.assertEqual(len(lines), 12)
        self.assertTrue(len(lines) > 5)
        self.assertTrue(all("error" not in r for r in records))
        self.assertEqual(stats["slices"], 3)
        self.assertEqual(len(calls), 3)
        self.assertEqual(calls[0], (0, 12, 5))
        self.assertEqual(calls[1][1], 7)
        self.assertEqual(calls[2][1], 2)

    def test_short_page_ends_the_slice(self):
        store = [(1, "a"), (2, "b"), (3, "c")]
        calls = []

        def fetch(start_ns, end_ns, limit):
            calls.append((start_ns, end_ns, limit))
            chosen = [(ts, line) for ts, line in store if start_ns <= ts < end_ns][-limit:]
            return _payload(chosen), None

        records = list(
            exp.iter_loki_export_records(
                fetch,
                start_ns=0,
                end_ns=10,
                slice_ns=10,
                page_limit=5,
            )
        )
        self.assertEqual([r["line"] for r in records], ["a", "b", "c"])
        self.assertEqual(len(calls), 1)

    def test_empty_loki_yields_no_records(self):
        records = list(
            exp.iter_loki_export_records(
                _fetch_from([]),
                start_ns=0,
                end_ns=100,
                slice_ns=50,
                page_limit=5,
            )
        )
        self.assertEqual(records, [])

    def test_fatal_query_error_stops(self):
        calls = []

        def fetch(start_ns, end_ns, limit):
            calls.append((start_ns, end_ns))
            return None, "loki 400: past lookback"

        records = list(
            exp.iter_loki_export_records(
                fetch,
                start_ns=0,
                end_ns=200,
                slice_ns=100,
                page_limit=5,
            )
        )
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["error"], "loki 400: past lookback")
        self.assertEqual(len(calls), 1)

    def test_transient_timeout_bisects_and_continues(self):
        store = [(150, "new-a"), (160, "new-b")]
        calls = []

        def fetch(start_ns, end_ns, limit):
            calls.append((start_ns, end_ns))
            if end_ns <= 100:
                return None, "loki: ReadTimeout: timed out"
            chosen = [(ts, line) for ts, line in store if start_ns <= ts < end_ns][-limit:]
            return _payload(chosen), None

        records = list(
            exp.iter_loki_export_records(
                fetch,
                start_ns=0,
                end_ns=200,
                slice_ns=100,
                page_limit=5,
                timeout_floor_ns=100,
            )
        )
        lines = [r["line"] for r in records if "line" in r]
        errors = [r for r in records if "error" in r]
        self.assertEqual(lines, ["new-a", "new-b"])
        self.assertEqual(len(errors), 1)
        self.assertIn("timeout", errors[0]["error"].lower())
        self.assertEqual(calls[0], (100, 200))
        self.assertTrue(any(end <= 100 for _start, end in calls))

    def test_timeout_stops_at_floor_and_does_not_recurse_to_1ns(self):
        widths = []

        def fetch(start_ns, end_ns, limit):
            widths.append(end_ns - start_ns)
            return None, "loki: ReadTimeout: timed out"

        records = list(
            exp.iter_loki_export_records(
                fetch,
                start_ns=0,
                end_ns=80,
                slice_ns=80,
                page_limit=5,
                timeout_floor_ns=10,
                timeout_gaps_max=100,
            )
        )
        self.assertTrue(widths)
        self.assertGreaterEqual(min(widths), 10)
        self.assertNotIn(1, widths)
        self.assertTrue(any(r.get("error") for r in records))

    def test_other_query_error_records_gap_and_continues(self):
        store = [(150, "kept")]
        calls = []

        def fetch(start_ns, end_ns, limit):
            calls.append((start_ns, end_ns))
            if end_ns <= 100:
                return None, "loki 500: exploded"
            chosen = [(ts, line) for ts, line in store if start_ns <= ts < end_ns][-limit:]
            return _payload(chosen), None

        records = list(
            exp.iter_loki_export_records(
                fetch,
                start_ns=0,
                end_ns=200,
                slice_ns=100,
                page_limit=5,
            )
        )
        lines = [r["line"] for r in records if "line" in r]
        errors = [r for r in records if "error" in r]
        self.assertEqual(lines, ["kept"])
        self.assertEqual(len(errors), 1)
        self.assertIn("500", errors[0]["error"])
        self.assertEqual(len(calls), 2)

    def test_nanosecond_full_page_writes_truncated(self):
        store = [(5, "x"), (5, "y"), (5, "z")]
        records = list(
            exp.iter_loki_export_records(
                _fetch_from(store),
                start_ns=5,
                end_ns=6,
                slice_ns=1,
                page_limit=2,
            )
        )
        lines = [r["line"] for r in records if "error" not in r]
        errors = [r for r in records if r.get("error") == "truncated"]
        self.assertEqual(lines, ["y", "z"])
        self.assertEqual(len(errors), 1)


class SplitTests(unittest.TestCase):
    def test_part_max_bytes_is_9_99_mb(self):
        self.assertEqual(exp.LOKI_EXPORT_PART_MAX_BYTES, 9_990_000)
        self.assertEqual(exp.LOKI_EXPORT_PART_EXT, "ndjson.txt")

    def test_lookback_is_24h(self):
        self.assertEqual(exp.LOKI_EXPORT_LOOKBACK_NS, 24 * 3600 * 1_000_000_000)

    def test_default_query_is_speechagent(self):
        self.assertEqual(exp._DEFAULT_EXPORT_QUERY, '{compose_project="speechagent"}')
        if not __import__("os").environ.get("LOKI_EXPORT_QUERY", "").strip():
            self.assertEqual(exp.LOKI_EXPORT_QUERY, '{compose_project="speechagent"}')

    def test_lines_under_cap_stay_one_part(self):
        recs = [{"line": "a"}, {"line": "b"}, {"line": "c"}]
        lines = _encoded(recs)
        parts = list(exp.iter_export_parts(iter(recs), stamp="t", max_bytes=10_000))
        self.assertEqual(len(parts), 1)
        self.assertFalse(parts[0]["oversized"])
        self.assertEqual(parts[0]["part"], 1)
        self.assertEqual(parts[0]["filename"], "loki-debug-t-part001.ndjson.txt")
        self.assertEqual(parts[0]["body"], b"".join(lines))
        self.assertEqual(parts[0]["nbytes"], len(parts[0]["body"]))
        self.assertLessEqual(parts[0]["nbytes"], 10_000)

    def test_line_that_crosses_cap_starts_next_part(self):
        recs = [{"n": 1}, {"n": 2}, {"n": 3}]
        lines = _encoded(recs)
        cap = len(lines[0]) + len(lines[1])
        parts = list(exp.iter_export_parts(iter(recs), stamp="t", max_bytes=cap))
        self.assertEqual(len(parts), 2)
        self.assertEqual(parts[0]["nbytes"], cap)
        self.assertLessEqual(parts[0]["nbytes"], cap)
        self.assertEqual(parts[1]["nbytes"], len(lines[2]))
        self.assertLessEqual(parts[1]["nbytes"], cap)
        self.assertTrue(all(not p["oversized"] for p in parts))
        self.assertEqual(
            [p["filename"] for p in parts],
            [
                "loki-debug-t-part001.ndjson.txt",
                "loki-debug-t-part002.ndjson.txt",
            ],
        )
        self.assertEqual(b"".join(p["body"] for p in parts), b"".join(lines))

    def test_default_cap_keeps_small_export_in_one_part(self):
        recs = [{"n": i} for i in range(20)]
        parts = list(exp.iter_export_parts(iter(recs), stamp="stamp"))
        self.assertEqual(len(parts), 1)
        self.assertLessEqual(parts[0]["nbytes"], exp.LOKI_EXPORT_PART_MAX_BYTES)
        self.assertFalse(parts[0]["oversized"])
        self.assertEqual(b"".join(p["body"] for p in parts), b"".join(_encoded(recs)))

    def test_oversized_line_is_its_own_part(self):
        big = {"line": "x" * 80}
        small = {"line": "y"}
        cap = 20
        big_line = exp.encode_export_line(big).encode("utf-8")
        small_line = exp.encode_export_line(small).encode("utf-8")
        self.assertGreater(len(big_line), cap)
        self.assertLessEqual(len(small_line), cap)
        parts = list(exp.iter_export_parts(iter([big, small]), stamp="t", max_bytes=cap))
        self.assertEqual(len(parts), 2)
        self.assertTrue(parts[0]["oversized"])
        self.assertEqual(parts[0]["nbytes"], len(big_line))
        self.assertGreater(parts[0]["nbytes"], cap)
        self.assertFalse(parts[1]["oversized"])
        self.assertEqual(parts[1]["nbytes"], len(small_line))
        self.assertLessEqual(parts[1]["nbytes"], cap)
        self.assertEqual(b"".join(p["body"] for p in parts), big_line + small_line)

    def test_empty_records_yield_no_parts(self):
        self.assertEqual(list(exp.iter_export_parts(iter([]), stamp="t")), [])

    def test_completeness_record_joins_with_lines(self):
        recs = [{"line": "a"}]
        stats = {"lines": 1, "slices": 1, "errors": 0, "truncated": 0}
        all_recs = recs + [exp.export_completeness_record(stats)]
        parts = list(exp.iter_export_parts(iter(all_recs), stamp="t", max_bytes=10_000))
        self.assertEqual(len(parts), 1)
        expected = b"".join(_encoded(all_recs))
        self.assertEqual(parts[0]["body"], expected)
        last = json.loads(parts[0]["body"].splitlines()[-1])
        self.assertTrue(last["completeness"])
        self.assertTrue(last["complete"])
        self.assertEqual(last["order"], "newest_slice_first")
        self.assertEqual(last["outcome"], "ok")


class ZipTests(unittest.TestCase):
    def test_zip_entries_match_unsplit_export(self):
        recs = [{"n": 1}, {"n": 2}, {"n": 3}]
        stats = {"lines": 3, "slices": 1, "errors": 0, "truncated": 0}
        all_recs = recs + [exp.export_completeness_record(stats)]
        expected = b"".join(_encoded(all_recs))
        with tempfile.TemporaryDirectory() as td:
            path = str(Path(td) / "out.zip")
            out = exp.write_export_zip(path, iter(all_recs), stamp="t")
            with zipfile.ZipFile(path) as zf:
                self.assertIsNone(zf.testzip())
                names = zf.namelist()
                joined = b"".join(zf.read(name) for name in names)
        self.assertEqual(joined, expected)
        self.assertEqual(out["capped"], 0)
        last = json.loads(joined.splitlines()[-1])
        self.assertTrue(last["completeness"])
        self.assertTrue(last["complete"])
        self.assertEqual(last["outcome"], "ok")

    def test_zip_entry_sizes_under_cap(self):
        recs = [{"n": i} for i in range(5)]
        lines = _encoded(recs)
        cap = len(lines[0]) + 1
        with tempfile.TemporaryDirectory() as td:
            path = str(Path(td) / "out.zip")
            exp.write_export_zip(path, iter(recs), stamp="t", max_bytes=cap)
            with zipfile.ZipFile(path) as zf:
                self.assertIsNone(zf.testzip())
                for info in zf.infolist():
                    self.assertLessEqual(info.file_size, cap)

    def test_zip_oversized_entry_is_allowed(self):
        big = {"line": "x" * 80}
        small = {"line": "y"}
        cap = 20
        big_line = exp.encode_export_line(big).encode("utf-8")
        self.assertGreater(len(big_line), cap)
        with tempfile.TemporaryDirectory() as td:
            path = str(Path(td) / "out.zip")
            exp.write_export_zip(path, iter([big, small]), stamp="t", max_bytes=cap)
            with zipfile.ZipFile(path) as zf:
                names = zf.namelist()
                self.assertGreater(len(zf.read(names[0])), cap)
                for name in names[1:]:
                    self.assertLessEqual(len(zf.read(name)), cap)

    def test_zip_is_readable(self):
        recs = [{"line": "a"}, {"line": "b"}]
        with tempfile.TemporaryDirectory() as td:
            path = str(Path(td) / "out.zip")
            exp.write_export_zip(path, iter(recs), stamp="t")
            with zipfile.ZipFile(path) as zf:
                self.assertIsNone(zf.testzip())

    def test_zip_names_and_order(self):
        recs = [{"n": 1}, {"n": 2}, {"n": 3}]
        lines = _encoded(recs)
        cap = len(lines[0]) + 1
        with tempfile.TemporaryDirectory() as td:
            path = str(Path(td) / "out.zip")
            exp.write_export_zip(path, iter(recs), stamp="t", max_bytes=cap)
            with zipfile.ZipFile(path) as zf:
                names = zf.namelist()
        self.assertEqual(
            names,
            [f"loki-debug-t-part{i:03d}.ndjson.txt" for i in range(1, len(names) + 1)],
        )
        self.assertEqual(names, sorted(names))
        self.assertGreaterEqual(len(names), 2)

    def test_empty_export_still_yields_valid_zip(self):
        stats = {"lines": 0, "slices": 1, "errors": 0, "truncated": 0}
        recs = [exp.export_completeness_record(stats)]
        with tempfile.TemporaryDirectory() as td:
            path = str(Path(td) / "out.zip")
            exp.write_export_zip(path, iter(recs), stamp="t")
            with zipfile.ZipFile(path) as zf:
                self.assertIsNone(zf.testzip())
                names = zf.namelist()
                self.assertEqual(names, ["loki-debug-t-part001.ndjson.txt"])
                last = json.loads(zf.read(names[0]).splitlines()[-1])
        self.assertTrue(last["completeness"])
        self.assertTrue(last["complete"])
        self.assertEqual(last["outcome"], "empty")

    def test_zip_raw_cap_writes_capped_completeness(self):
        recs = [{"n": 1}, {"n": 2}, {"n": 3}]
        lines = _encoded(recs)
        part_cap = len(lines[0]) + 1
        with tempfile.TemporaryDirectory() as td:
            path = str(Path(td) / "out.zip")
            out = exp.write_export_zip(
                path,
                iter(recs),
                stamp="t",
                max_bytes=part_cap,
                raw_cap=len(lines[0]),
            )
            with zipfile.ZipFile(path) as zf:
                names = zf.namelist()
                last = json.loads(zf.read(names[-1]).splitlines()[-1])
        self.assertEqual(out["capped"], 1)
        self.assertTrue(last["completeness"])
        self.assertFalse(last["complete"])
        self.assertEqual(last["outcome"], "capped")


class DashboardContractTests(unittest.TestCase):
    def test_dashboard_and_routes_have_export_hrefs(self):
        dash = (_DIR / "templates" / "dashboard.html").read_text(encoding="utf-8")
        routes = (_DIR / "app.py").read_text(encoding="utf-8")
        self.assertIn('href="/api/logs/export"', dash)
        self.assertIn("Export all Loki logs", dash)
        self.assertIn(".ndjson.txt", dash)
        self.assertIn("{compose_project=\"speechagent\"}", dash)
        self.assertIn("24h", dash)
        self.assertIn('id="export-loki-btn"', dash)
        self.assertIn('id="export-loki-split-btn"', dash)
        self.assertIn("Export split loki logs", dash)
        self.assertIn('class="split-export"', dash)
        self.assertIn("9.99 MB", dash)
        self.assertLess(dash.index('id="export-loki-btn"'), dash.index('id="export-loki-split-btn"'))
        self.assertIn('href="/api/logs/export-zip"', dash)
        self.assertIn('id="purge-loki-btn"', dash)
        self.assertIn("Purge all Loki logs", dash)
        self.assertIn("deletes every one of those lines", dash)
        self.assertIn("within a minute or two", dash)
        self.assertLess(dash.index('id="export-loki-split-btn"'), dash.index('id="purge-loki-btn"'))
        self.assertNotIn('href="/api/logs/purge"', dash)
        self.assertIn('method: "POST"', dash)
        self.assertIn("cannot be undone", dash)
        self.assertNotIn("createObjectURL", dash)
        self.assertNotIn("/api/logs/export-split", dash)
        self.assertNotIn("/api/logs/export-split", routes)
        self.assertIn('@app.get("/api/logs/export")', routes)
        self.assertIn('@app.get("/api/logs/export-zip")', routes)
        self.assertIn('@app.post("/api/logs/purge")', routes)
        self.assertIn("loki-debug-{stamp}.ndjson.txt", routes)
        self.assertNotIn("createObjectURL", routes)
        self.assertIn('id="patient-link"', dash)
        self.assertIn("/patient", dash)
        self.assertIn('id="examples-link"', dash)
        self.assertIn("/examples", dash)
        self.assertIn("test visits", dash)
        patient = dash[dash.index('id="patient-link"') : dash.index("Open /patient")]
        examples = dash[dash.index('id="examples-link"') : dash.index("Open /examples")]
        self.assertIn('target="_blank"', patient)
        self.assertIn('target="_blank"', examples)

    def test_loki_lookback_and_grpc_sizes(self):
        loki = (ROOT / "obs" / "loki.yml").read_text(encoding="utf-8")
        self.assertIn("max_query_lookback: 24h", loki)
        self.assertIn("grpc_server_max_recv_msg_size: 67108864", loki)
        self.assertIn("grpc_server_max_send_msg_size: 67108864", loki)
        self.assertIn("deletion_mode: filter-and-delete", loki)
        self.assertIn("delete_request_cancel_period: 0s", loki)
        self.assertIn("compaction_interval: 30s", loki)

    def test_compose_publishes_admin_ui(self):
        compose = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
        self.assertIn("admin-ui:", compose)
        self.assertIn("${ADMIN_PORT:-3390}:8090", compose)
        self.assertIn("LOKI_URL: ${LOKI_URL:-http://loki:3100}", compose)


class PurgeTests(unittest.TestCase):
    def test_purge_posts_unix_seconds_and_the_export_query(self):
        class Fake:
            def __init__(self) -> None:
                self.calls = []

            def post(self, url, params=None, headers=None):
                self.calls.append({"url": url, "params": params, "headers": headers})

                class R:
                    status_code = 204
                    text = ""

                return R()

        fake = Fake()
        info, err = exp.httpx_loki_purge(
            "http://loki:3100", start_s=1730000000, end_s=1730003600, client=fake
        )
        self.assertIsNone(err)
        self.assertEqual(info["query"], '{compose_project="speechagent"}')
        self.assertEqual(info["start_s"], 1730000000)
        self.assertEqual(info["end_s"], 1730003600)
        self.assertEqual(info["status"], 204)
        self.assertEqual(len(fake.calls), 2)
        self.assertTrue(fake.calls[0]["url"].endswith("/flush"))
        delete = fake.calls[1]
        self.assertTrue(delete["url"].endswith("/loki/api/v1/delete"))
        self.assertEqual(delete["params"]["query"], '{compose_project="speechagent"}')
        self.assertEqual(delete["params"]["start"], "1730000000")
        self.assertEqual(delete["params"]["end"], "1730003600")
        self.assertEqual(len(delete["params"]["start"]), 10)
        self.assertEqual(len(delete["params"]["end"]), 10)
        self.assertEqual(delete["headers"]["X-Scope-OrgID"], "fake")

    def test_purge_rejects_nanoseconds(self):
        class Fake:
            def post(self, url, params=None, headers=None):
                raise AssertionError("must not call Loki")

        info, err = exp.httpx_loki_purge(
            "http://loki:3100", start_s=1730000000000000000, end_s=1730003600000000000, client=Fake()
        )
        self.assertIsNone(info)
        self.assertIn("unix seconds", err)

    def test_purge_reports_loki_error(self):
        class Fake:
            def post(self, url, params=None, headers=None):
                class R:
                    status_code = 400
                    text = "start time not set"

                return R()

        info, err = exp.httpx_loki_purge(
            "http://loki:3100", start_s=1730000000, end_s=1730003600, client=Fake()
        )
        self.assertIsNone(info)
        self.assertIn("loki 400", err)


if __name__ == "__main__":
    unittest.main()

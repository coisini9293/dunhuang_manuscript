#!/usr/bin/env python3
"""Dunhuang manuscript demo server.

Serves the current static site and answers the frontend API with saved
replay assets. It does not run the stitching or DiffHDR models.
"""

from __future__ import annotations

import hashlib
import json
import mimetypes
import os
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

ROOT = Path(__file__).resolve().parent
WEB_ROOT = (ROOT / "web").resolve()
MAX_UPLOAD_BYTES = 32 * 1024 * 1024
REJOIN_RESULT = WEB_ROOT / "assets" / "rejoin" / "panorama_reference.png"
REPLAY_INPUT = WEB_ROOT / "assets" / "replay" / "input.png"
REPLAY_RESULT = WEB_ROOT / "assets" / "replay" / "result.png"

OCR_BEFORE = "海體須彌微塵芥子一眾徧"
OCR_AFTER = "大威大智彿神通甚深甚廣甚"

_lock = threading.Lock()
_rejoin_jobs: dict[str, dict[str, Any]] = {}
_cases: dict[str, dict[str, Any]] = {}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


PANORAMA_SHA256 = ""
REPLAY_INPUT_SHA256 = ""
REPLAY_RESULT_SHA256 = ""


def load_hashes() -> None:
    global PANORAMA_SHA256, REPLAY_INPUT_SHA256, REPLAY_RESULT_SHA256
    missing = [path for path in (REJOIN_RESULT, REPLAY_INPUT, REPLAY_RESULT) if not path.is_file()]
    if missing:
        names = ", ".join(str(path.relative_to(ROOT)) for path in missing)
        raise FileNotFoundError(f"Demo replay assets are missing: {names}")
    PANORAMA_SHA256 = sha256_file(REJOIN_RESULT)
    REPLAY_INPUT_SHA256 = sha256_file(REPLAY_INPUT)
    REPLAY_RESULT_SHA256 = sha256_file(REPLAY_RESULT)


def parse_multipart(content_type: str, body: bytes) -> dict[str, bytes]:
    marker = "boundary="
    if marker not in content_type:
        raise ValueError("multipart boundary is missing")
    boundary = content_type.split(marker, 1)[1].strip().strip('"')
    if not boundary:
        raise ValueError("multipart boundary is empty")
    delimiter = b"--" + boundary.encode("utf-8")
    fields: dict[str, bytes] = {}
    for raw_part in body.split(delimiter):
        part = raw_part
        if part.startswith(b"\r\n"):
            part = part[2:]
        if part.endswith(b"\r\n"):
            part = part[:-2]
        if not part or part == b"--" or part.startswith(b"--"):
            continue
        header_blob, separator, data = part.partition(b"\r\n\r\n")
        if not separator:
            continue
        name = None
        for line in header_blob.decode("utf-8", "replace").split("\r\n"):
            if not line.lower().startswith("content-disposition:"):
                continue
            for item in line.split(";"):
                item = item.strip()
                if item.startswith("name="):
                    name = item.split("=", 1)[1].strip().strip('"')
        if name:
            fields[name] = data
    return fields


def rejoin_snapshot(job: dict[str, Any]) -> dict[str, Any]:
    elapsed = time.time() - float(job["created_at"])
    if elapsed < 1.1:
        status, progress, phase = "RUNNING", 36, "演示回放 · 读取保存样例"
    elif elapsed < 2.2:
        status, progress, phase = "RUNNING", 74, "演示回放 · 载入保存全景"
    else:
        status, progress, phase = "COMPLETE", 100, "演示回放 · 保存样例已就绪"
    payload: dict[str, Any] = {
        "job_id": job["job_id"],
        "status": status,
        "progress": progress,
        "phase": phase,
        "demo": True,
        "note": "线上演示返回项目里已保存的缀合样例，不是根据刚上传的两张图重新计算。",
    }
    if status == "COMPLETE":
        payload["result"] = {
            "stitched_sha256": PANORAMA_SHA256,
            "source": "assets/rejoin/panorama_reference.png",
        }
    return payload


def case_snapshot(case: dict[str, Any]) -> dict[str, Any]:
    status = "CREATED"
    if case.get("analyzed"):
        elapsed = time.time() - float(case["analyzed_at"])
        status = "ANALYSIS_COMPLETE" if elapsed >= 1.2 else "ANALYSIS_RUNNING"
    return {
        "case_id": case["case_id"],
        "status": status,
        "input_sha256": case["input_sha256"],
        "demo": True,
        "note": "线上演示返回保存的 G2075 文献样例，不是对刚上传图片的新 OCR。",
    }


class DemoHandler(BaseHTTPRequestHandler):
    server_version = "DunhuangDemo/1.0"

    def log_message(self, fmt: str, *args: object) -> None:
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    def do_GET(self) -> None:
        self._dispatch()

    def do_POST(self) -> None:
        self._dispatch()

    def do_HEAD(self) -> None:
        self._dispatch(include_body=False)

    def _dispatch(self, include_body: bool = True) -> None:
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        try:
            if path.startswith("/api/"):
                self._handle_api(path, include_body=include_body)
                return
            if self.command not in {"GET", "HEAD"}:
                self._send_json(405, {"error": "method_not_allowed"}, include_body=include_body)
                return
            self._serve_static(path, include_body=include_body)
        except Exception as exc:  # noqa: BLE001 - surface unexpected demo errors
            self.log_message("request failed: %s", exc)
            if path.startswith("/api/"):
                self._send_json(500, {"error": "demo_server_error", "detail": str(exc)}, include_body=include_body)
            else:
                self._send_text(500, "页面暂时无法打开", include_body=include_body)

    def _read_body(self) -> bytes:
        length_header = self.headers.get("Content-Length", "0")
        try:
            length = int(length_header)
        except ValueError as exc:
            raise ValueError("invalid content length") from exc
        if length < 0 or length > MAX_UPLOAD_BYTES:
            raise ValueError("upload is too large")
        return self.rfile.read(length) if length else b""

    def _handle_api(self, path: str, include_body: bool) -> None:
        if path == "/api/health" and self.command in {"GET", "HEAD"}:
            self._send_json(
                200,
                {
                    "ok": True,
                    "mode": "demo",
                    "note": "Saved replay only. Models are not loaded.",
                },
                include_body=include_body,
            )
            return

        if path == "/api/rejoin" and self.command == "POST":
            fields = parse_multipart(self.headers.get("Content-Type", ""), self._read_body())
            if not fields.get("fragment_a") or not fields.get("fragment_b"):
                self._send_json(400, {"error": "fragment_a and fragment_b are required"}, include_body=include_body)
                return
            job_id = uuid.uuid4().hex[:12]
            job = {"job_id": job_id, "created_at": time.time()}
            with _lock:
                _rejoin_jobs[job_id] = job
            self._send_json(200, {"job_id": job_id, "status": "QUEUED", "demo": True}, include_body=include_body)
            return

        if path.startswith("/api/rejoin/"):
            parts = [part for part in path.split("/") if part]
            if len(parts) not in {3, 4} or parts[0] != "api" or parts[1] != "rejoin":
                self._send_json(404, {"error": "not_found"}, include_body=include_body)
                return
            job_id = parts[2]
            with _lock:
                job = _rejoin_jobs.get(job_id)
            if job is None:
                self._send_json(404, {"error": "rejoin_job_not_found"}, include_body=include_body)
                return
            if len(parts) == 4 and parts[3] == "result" and self.command in {"GET", "HEAD"}:
                snapshot = rejoin_snapshot(job)
                if snapshot["status"] != "COMPLETE":
                    self._send_json(409, {"error": "rejoin_result_not_ready"}, include_body=include_body)
                    return
                self._send_file(REJOIN_RESULT, "image/png", include_body=include_body)
                return
            if len(parts) == 3 and self.command in {"GET", "HEAD"}:
                self._send_json(200, rejoin_snapshot(job), include_body=include_body)
                return
            self._send_json(404, {"error": "not_found"}, include_body=include_body)
            return

        if path == "/api/cases" and self.command == "POST":
            fields = parse_multipart(self.headers.get("Content-Type", ""), self._read_body())
            image = fields.get("image")
            if not image:
                self._send_json(400, {"error": "image is required"}, include_body=include_body)
                return
            case_id = uuid.uuid4().hex[:8].upper()
            case = {
                "case_id": case_id,
                "input_sha256": sha256_bytes(image),
                "analyzed": False,
                "analyzed_at": 0.0,
                "source_rejoin_job_id": fields.get("source_rejoin_job_id", b"").decode("utf-8", "replace"),
            }
            with _lock:
                _cases[case_id] = case
            self._send_json(
                200,
                {
                    "case_id": case_id,
                    "input_sha256": case["input_sha256"],
                    "demo": True,
                    "replay_input_sha256": REPLAY_INPUT_SHA256,
                },
                include_body=include_body,
            )
            return

        if path.startswith("/api/cases/"):
            self._handle_case(path, include_body=include_body)
            return

        self._send_json(404, {"error": "not_found"}, include_body=include_body)

    def _handle_case(self, path: str, include_body: bool) -> None:
        parts = [part for part in path.split("/") if part]
        if len(parts) < 3 or parts[0] != "api" or parts[1] != "cases":
            self._send_json(404, {"error": "not_found"}, include_body=include_body)
            return
        case_id = parts[2]
        with _lock:
            case = _cases.get(case_id)
        if case is None:
            self._send_json(404, {"error": "case_not_found"}, include_body=include_body)
            return

        action = parts[3:] 
        if not action and self.command in {"GET", "HEAD"}:
            self._send_json(200, case_snapshot(case), include_body=include_body)
            return
        if action == ["analyze"] and self.command == "POST":
            with _lock:
                case["analyzed"] = True
                case["analyzed_at"] = time.time()
            self._send_json(200, {"case_id": case_id, "status": "ANALYSIS_RUNNING", "demo": True}, include_body=include_body)
            return
        if action == ["candidate-bundle"] and self.command in {"GET", "HEAD"}:
            if case_snapshot(case)["status"] != "ANALYSIS_COMPLETE":
                self._send_json(409, {"error": "analysis_not_complete"}, include_body=include_body)
                return
            self._send_json(
                200,
                {
                    "case_id": case_id,
                    "demo": True,
                    "candidate_bundle_sha256": REPLAY_RESULT_SHA256,
                    "regions": [
                        {
                            "region_id": "0000",
                            "ocr_before": OCR_BEFORE,
                            "ocr_after": OCR_AFTER,
                            "source": "saved replay case 8F45998B",
                        }
                    ],
                },
                include_body=include_body,
            )
            return
        if action == ["rag", "search"] and self.command == "POST":
            raw = self._read_body()
            try:
                query = json.loads(raw.decode("utf-8") or "{}")
            except json.JSONDecodeError:
                self._send_json(400, {"error": "invalid_json"}, include_body=include_body)
                return
            if not isinstance(query, dict) or not query.get("region_id"):
                self._send_json(400, {"error": "region_id is required"}, include_body=include_body)
                return
            self._send_json(
                200,
                {
                    "case_id": case_id,
                    "region_id": query.get("region_id"),
                    "demo": True,
                    "candidate_count": 2,
                    "candidates": [
                        {
                            "rank": 1,
                            "text": "攝於大千",
                            "citation": "G083n2075_p0007a11–a15",
                            "title": "御製釋迦牟尼佛讚",
                        },
                        {
                            "rank": 2,
                            "text": "徧攝於大",
                            "citation": "G083n2075_p0007a11–a15",
                            "title": "御製釋迦牟尼佛讚",
                        },
                    ],
                    "note": "候选来自页面已保存的 G2075 样例，不是本次重新检索 CBETA。",
                },
                include_body=include_body,
            )
            return
        self._send_json(404, {"error": "not_found"}, include_body=include_body)

    def _serve_static(self, path: str, include_body: bool) -> None:
        relative = "index.html" if path in {"", "/"} else path.lstrip("/")
        target = (WEB_ROOT / relative).resolve()
        if WEB_ROOT not in target.parents and target != WEB_ROOT:
            self._send_text(403, "forbidden", include_body=include_body)
            return
        if target.is_dir():
            target = target / "index.html"
        if not target.is_file():
            self._send_text(404, "页面不存在", include_body=include_body)
            return
        content_type = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        self._send_file(target, content_type, include_body=include_body)

    def _send_file(self, path: Path, content_type: str, include_body: bool) -> None:
        data = path.read_bytes() if include_body else b""
        size = path.stat().st_size
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(size if not include_body else len(data)))
        self.send_header("Cache-Control", "public, max-age=300")
        self.end_headers()
        if include_body:
            self.wfile.write(data)

    def _send_json(self, status: int, payload: dict[str, Any], include_body: bool) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if include_body:
            self.wfile.write(raw)

    def _send_text(self, status: int, message: str, include_body: bool) -> None:
        raw = message.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        if include_body:
            self.wfile.write(raw)


def main() -> None:
    load_hashes()
    port = int(os.environ.get("PORT", "8080"))
    server = ThreadingHTTPServer(("0.0.0.0", port), DemoHandler)
    print(f"Dunhuang demo listening on 0.0.0.0:{port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()

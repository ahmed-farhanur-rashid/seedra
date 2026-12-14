"""Loopback-only human rectangle collection, isolated from segmentation annotations."""

import io
import json
import secrets
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

from filelock import FileLock

from ..schema import canonical, fingerprint, publish_json
from . import study
from .evidence import read, require


def history(folder, manifest, case):
    latest = None
    path = folder / "boxes" / case["id"]
    for n, item in enumerate(sorted(path.glob("*.json")), 1):
        record = read(item)
        require(
            item.name == f"{n:08d}.json"
            and record["id"] == case["id"]
            and record["raw_sha256"] == case["raw_sha256"]
            and record["cohort"] == fingerprint(manifest)
            and record["parent"] == (fingerprint(latest) if latest else None)
            and record["reviewer"].strip()
            and record["verified"] is True,
            "box provenance",
        )
        study.validate_box(record["box"], case["size"])
        latest = record
    return latest


def save(folder, manifest, case, payload):
    study.validate_box(payload["box"], case["size"])
    require(
        payload["verified"] is True
        and isinstance(payload["reviewer"], str)
        and 0 < len(payload["reviewer"].strip()) <= 100,
        "explicit reviewer confirmation",
    )
    with FileLock(str(folder / "boxes.lock")):
        require(not (folder / "sealed.json").exists(), "collection sealed")
        last = history(folder, manifest, case)
        require(payload["parent"] == (fingerprint(last) if last else None), "reload stale box")
        path = folder / "boxes" / case["id"]
        next_id = len(list(path.glob("*.json"))) + 1
        record = {
            "id": case["id"],
            "raw_sha256": case["raw_sha256"],
            "cohort": fingerprint(manifest),
            "box": payload["box"],
            "parent": payload["parent"],
            "verified": True,
            "reviewer": payload["reviewer"].strip(),
            "at": datetime.now(UTC).isoformat(),
        }
        publish_json(path / f"{next_id:08d}.json", record)


def seal(folder, manifest):
    with FileLock(str(folder / "boxes.lock")):
        records = {c["id"]: history(folder, manifest, c) for c in manifest["cases"]}
        require(
            len(records) == 64 and all(records.values()), "all 64 boxes required before prediction"
        )
        receipt = {
            "cohort": fingerprint(manifest),
            "references": {i: fingerprint(r) for i, r in records.items()},
        }
        publish_json(folder / "sealed.json", receipt)
        return records, receipt


def serve(root, port):
    folder, manifest, pool, _ = study.load(root)
    require(not (folder / "sealed.json").exists(), "collection sealed")
    cases = {c["id"]: c for c in manifest["cases"]}
    token = secrets.token_urlsafe(32)

    class Handler(BaseHTTPRequestHandler):
        def reply(self, data, mime="application/json"):
            if mime == "application/json":
                data = canonical(data).encode()
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.headers.get("Host") != authority:
                return self.send_error(403)
            route = urlsplit(self.path).path
            try:
                if route == "/":
                    self.reply(
                        (root / "tools/crop_review.html").read_bytes(), "text/html; charset=utf-8"
                    )
                elif route == "/queue":
                    queue = []
                    for sid, case in cases.items():
                        last = history(folder, manifest, case)
                        queue.append(
                            {
                                "id": sid,
                                "box": last["box"] if last else None,
                                "parent": fingerprint(last) if last else None,
                            }
                        )
                    self.reply({"cases": queue, "token": token})
                elif route.startswith("/image/") and route[7:] in cases:
                    _, image = study.photo(root, pool[route[7:]])
                    out = io.BytesIO()
                    image.save(out, format="PNG", compress_level=1)
                    self.reply(out.getvalue(), "image/png")
                else:
                    self.send_error(404)
            except (ValueError, KeyError, TypeError, OSError):
                self.send_error(400, "Image or record integrity failure")

        def do_POST(self):
            if (
                self.path != "/confirm"
                or self.headers.get("Host") != authority
                or self.headers.get("Origin") != "http://" + authority
                or self.headers.get("X-Review-Token") != token
            ):
                return self.send_error(403)
            try:
                length = int(self.headers["Content-Length"])
                require(0 < length <= 4096, "payload size")
                data = json.loads(self.rfile.read(length))
                save(folder, manifest, cases[data["id"]], data)
                self.reply({"saved": True})
            except (ValueError, KeyError, TypeError, OSError):
                self.send_error(400, "Invalid or stale box, or review sealed")

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        authority = f"127.0.0.1:{server.server_port}"
        print("Open http://" + authority, flush=True)
        server.serve_forever()

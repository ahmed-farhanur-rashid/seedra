"""Loopback-only manual polygon annotation and immutable verified references."""

import base64
import io
import json
import os
import secrets
import tempfile
from datetime import UTC, datetime
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from random import Random
from urllib.parse import parse_qs, urlsplit

import cv2
import numpy as np
from filelock import FileLock
from PIL import Image

from ..data.evidence import srgb
from ..data.manifest import bundle
from ..schema import canonical, file_hash, fingerprint
from . import candidates, protocols
from .benchmark import read_mask, recipe
from .cohort import cohort, oriented
from .methods import METHODS


def rasterize(regions, size, base=None, *, preview=False):
    w, h = size
    if not isinstance(regions, list) or len(regions) > 1000 or (base is None and not regions):
        raise ValueError("draw at least one foreground contour")
    result = np.zeros((h, w), np.uint8) if base is None else base.astype("uint8").copy()
    if result.shape != (h, w):
        raise ValueError("candidate and image dimensions differ")
    for region in regions:
        points = np.asarray(region["points"], float)
        if (
            points.ndim != 2
            or points.shape[1] != 2
            or not 3 <= len(points) <= 50000
            or not np.isfinite(points).all()
            or (points < 0).any()
            or (points > 1).any()
            or region["mode"] not in ("include", "exclude")
        ):
            raise ValueError("invalid normalized polygon")
        pixels = np.rint(points * [w - 1, h - 1]).astype(np.int32)
        if cv2.contourArea(pixels) < 1:
            raise ValueError("degenerate contour")
        # Assign the covered pixels in edit order. Repeated fills are idempotent.
        cv2.fillPoly(result, [pixels], 1 if region["mode"] == "include" else 0)
    if not preview and (not result.any() or result.all()):
        raise ValueError("reference must distinguish specimen and background")
    return result.astype(bool)


def latest(directory):
    revisions = sorted((directory / "revisions").glob("[0-9]" * 8))
    return revisions[-1] if revisions else directory


def confirm(directory, case, cohort_id, size, payload, candidate=None):
    reviewer = payload["reviewer"].strip()
    if not reviewer or len(reviewer) > 100 or payload.get("verified") is not True:
        raise ValueError("reviewer identification and explicit human verification required")
    if payload.get("id") != case["id"] or payload.get("cohort") != cohort_id:
        raise ValueError("reference case or benchmark mismatch")
    mask = rasterize(payload["regions"], size, None if candidate is None else read_mask(candidate))
    if bool(payload.get("candidate")) != (candidate is not None):
        raise ValueError("candidate provenance is required")

    directory.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(directory.parent / (directory.name + ".lock"))):
        current = latest(directory)
        old = current / "review.json"
        parent = fingerprint(json.loads(old.read_text())) if old.is_file() else None
        if payload.get("parent") != parent:
            raise ValueError("reference changed in another session; reload before editing")
        dest = directory
        if parent:
            number = 1 if current == directory else int(current.name) + 1
            dest = directory / "revisions" / f"{number:08d}"
        write_reference(dest, mask, candidate, case, cohort_id, size, payload, reviewer, parent)


def write_reference(directory, mask, candidate, case, cohort_id, size, payload, reviewer, parent):
    with bundle(directory) as tmp:
        Image.fromarray(mask).save(tmp / "mask.png")
        if candidate is not None:
            (tmp / "base.png").write_bytes(candidate.read_bytes())
        record = {
            "schema": 1,
            "parent": parent,
            "source": "human_reviewed_candidate" if candidate else "manual_polygon",
            "candidate": payload.get("candidate"),
            "candidate_sha256": file_hash(tmp / "base.png") if candidate else None,
            "rejected": payload.get("rejected", []),
            "reviewer": reviewer,
            "verified": True,
            "reviewed_at": datetime.now(UTC).isoformat(),
            "id": case["id"],
            "role": case["role"],
            "raw_sha256": case["raw_sha256"],
            "cohort": cohort_id,
            "size": size,
            "regions": payload["regions"],
            "mask_sha256": file_hash(tmp / "mask.png"),
        }
        if "protocol" in case:
            record["protocol"] = case["protocol"]
            record["protocol_sha256"] = case["protocol_sha256"]
        (tmp / "review.json").write_text(canonical(record))


def reference(directory, case, cohort_id, size):
    directory = latest(directory)
    path = directory / "review.json"
    if not path.exists():
        raise ValueError("human reference outstanding: " + case["id"])
    record = json.loads(path.read_text())
    if (
        record["verified"] is not True
        or record["source"] not in ("manual_polygon", "human_reviewed_candidate")
        or not record["reviewer"].strip()
        or record["raw_sha256"] != case["raw_sha256"]
        or record["role"] != case["role"]
        or record["id"] != case["id"]
        or record["cohort"] != cohort_id
        or list(size) != record["size"]
        or file_hash(directory / "mask.png") != record["mask_sha256"]
    ):
        raise ValueError("incompatible reference")
    with Image.open(directory / "mask.png") as raw:
        mask = np.asarray(raw.convert("L")) != 0
    base = None
    if record["source"] == "human_reviewed_candidate":
        if file_hash(directory / "base.png") != record["candidate_sha256"]:
            raise ValueError("reviewed starting mask changed")
        base = read_mask(directory / "base.png")
    if not np.array_equal(mask, rasterize(record["regions"], size, base)):
        raise ValueError("reference differs from reviewed contours")
    return mask, fingerprint(record)


def review_cases(root, index, base, verification=False):
    cases = {c["id"]: c for c in index["cases"]}
    if not (
        verification or (base / "selection.json").exists() or (base / protocols.MANIFEST).exists()
    ):
        return cases, None
    layout = protocols.locked_protocol(root, index, base, prepare=True)
    digest = fingerprint(layout)
    return {
        sid: dict(cases[sid], protocol=group, protocol_sha256=digest)
        for group, ids in layout["queues"].items()
        for sid in ids
    }, digest


def validate_draft(payload, case):
    if payload.get("protocol_sha256") != case["protocol_sha256"]:
        raise ValueError("draft belongs to a different review protocol")
    if case["protocol"] == protocols.INDEPENDENT:
        states = [payload["state"], *(json.loads(s) for s in payload.get("history", []))]
        if any(s.get("slot") not in ("", "reviewed") or s.get("rejected") for s in states):
            raise ValueError("independent traces cannot use candidate masks")


def serve(root, port, *, verification=False):
    pool, index, base = cohort(root)
    cases, protocol_id = review_cases(root, index, base, verification)
    nonce = secrets.token_urlsafe(32)
    refroot = base / "references"
    version = recipe()
    preds = base / "predictions" / version
    drafts = base / "drafts"
    drafts.mkdir(exist_ok=True)

    extra = {v.name: v for v in candidates.plan(root).candidates}
    candidate_set = fingerprint(
        [
            version,
            [extra[name].model_dump() for name in sorted(extra)],
            candidates.implementation(),
        ]
    )

    def order(sid):
        if protocol_id:
            if cases[sid]["protocol"] == protocols.INDEPENDENT:
                return []
            # Mix original and additional methods together, without method-family slots.
            choices = [*METHODS, *sorted(extra)]
            Random(protocol_id + sid).shuffle(choices)
            return choices
        sequence = list(METHODS)
        Random(sid).shuffle(sequence)
        more = sorted(extra)
        Random(sid + "-extra").shuffle(more)
        return sequence + more

    def candidate_path(sid, slot, parent=None):
        if slot == "reviewed":
            directory = latest(refroot / sid)
            mask, digest = reference(directory, cases[sid], index["fingerprint"], size_for(sid))
            if parent != digest:
                raise ValueError("reference changed in another session; reload before editing")
            return directory / "mask.png", int(mask.sum())
        if cases[sid].get("protocol") == protocols.INDEPENDENT:
            raise ValueError("candidate masks are unavailable for independent traces")
        choices = order(sid)
        if len(slot) != 1 or not 0 <= ord(slot) - 65 < len(choices):
            raise ValueError("invalid blinded candidate")
        name = choices[ord(slot) - 65]
        if name in extra:
            directory, info = candidates.checked(
                base, version, extra[name], cases[sid], index["fingerprint"]
            )
            return directory / "mask.png", info["pixels"]
        d = preds / sid
        info = json.loads((d / "meta.json").read_text())
        path = d / (name + ".png")
        if (
            info["id"] != sid
            or info["sha"] != pool[sid]["sha256"]
            or info["recipe"] != version
            or info["cohort"] != index["fingerprint"]
            or file_hash(path) != info["methods"][name]["mask_sha"]
        ):
            raise ValueError("blinded candidate provenance mismatch")
        return path, info["methods"][name]["pixels"]

    @lru_cache(maxsize=1)
    def photo(sid):
        if sid not in cases:
            raise ValueError("unknown annotation case")
        return srgb(oriented(root, pool[sid]))

    @lru_cache(maxsize=200)
    def size_for(sid):
        image = photo(sid)
        thumb = image.copy()
        thumb.thumbnail((1024, 1024))
        return thumb.size

    from threading import Lock

    draft_lock = Lock()

    class Handler(BaseHTTPRequestHandler):
        def reply(self, body, mime="application/json", status=200):
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            try:
                self.get_resource()
            except (FileNotFoundError, ValueError, OSError, KeyError) as exc:
                self.reply(
                    canonical(
                        {
                            "error": f"Review asset unavailable for {self.path}. Check the raw location receipt and prediction integrity ({type(exc).__name__})."
                        }
                    ).encode(),
                    status=404,
                )

        def get_resource(self):
            if self.headers.get("Host") != self.server.authority:
                self.send_error(403)
                return
            route = urlsplit(self.path).path
            if route == "/":
                self.reply(
                    (root / "tools/annotate.html").read_bytes(),
                    "text/html; charset=utf-8",
                )
            elif route == "/queue":
                self.reply(
                    canonical(
                        {
                            "cohort": index["fingerprint"],
                            "token": nonce,
                            "candidateSet": candidate_set,
                            "protocol_sha256": protocol_id,
                            "cases": [
                                {
                                    "id": c["id"],
                                    "role": c["role"],
                                    "protocol": c.get("protocol"),
                                    "done": (refroot / c["id"] / "review.json").is_file(),
                                }
                                for c in cases.values()
                            ],
                        }
                    ).encode()
                )
            elif route.startswith("/case/") and route[6:] in cases:
                sid = route[6:]
                ready = (preds / sid / "meta.json").exists()
                draft = drafts / (sid + ".json")
                draft_data = json.loads(draft.read_text()) if draft.exists() else None
                if protocol_id and draft_data:
                    validate_draft(draft_data, cases[sid])
                available = []
                unavailable = []
                for j, name in enumerate(order(sid)):
                    slot = chr(65 + j)
                    if (
                        name in extra
                        and not candidates.directory(base, version, extra[name], sid).exists()
                    ):
                        if protocol_id:
                            unavailable.append(slot)
                        continue
                    try:
                        _, pixels = candidate_path(sid, slot)
                        if pixels:
                            available.append(slot)
                    except (KeyError, ValueError, OSError):
                        unavailable.append(slot)
                reviewed = latest(refroot / sid) / "review.json"
                saved = json.loads(reviewed.read_text()) if reviewed.is_file() else None
                if (
                    protocol_id
                    and saved
                    and (
                        saved.get("protocol_sha256") != protocol_id
                        or saved.get("protocol") != cases[sid]["protocol"]
                    )
                ):
                    raise ValueError("reference does not match the verification protocol")
                self.reply(
                    canonical(
                        {
                            "parent": fingerprint(saved) if saved else None,
                            "review": {
                                "slot": "reviewed",
                                "regions": [],
                                "points": [],
                                "rejected": saved["rejected"],
                                "mode": "include",
                            }
                            if saved
                            else None,
                            "available": [*available, "reviewed"] if saved else available,
                            "ready": ready,
                            "unavailable": unavailable,
                            "draft": draft_data,
                        }
                    ).encode()
                )
            elif route.startswith("/mask/"):
                parts = route.split("/")
                if len(parts) != 4 or parts[2] not in cases:
                    self.send_error(404)
                    return
                query = parse_qs(urlsplit(self.path).query)
                path, _ = candidate_path(parts[2], parts[3], query.get("revision", [None])[0])
                if not path.exists():
                    self.send_error(404)
                    return
                self.reply(path.read_bytes(), "image/png")
            elif route.startswith("/image/") and route[7:] in cases:
                image = photo(route[7:])
                out = io.BytesIO()
                image.save(out, format="PNG", compress_level=1)
                self.reply(out.getvalue(), "image/png")
            else:
                self.send_error(404)

        def do_POST(self):
            if (
                self.path not in ("/confirm", "/draft", "/preview")
                or self.headers.get("Host") != self.server.authority
                or self.headers.get("Origin") != "http://" + self.server.authority
                or self.headers.get("X-Review-Token") != nonce
            ):
                self.send_error(403)
                return
            try:
                length = int(self.headers["Content-Length"])
                if not 0 < length <= 4_000_000:
                    raise ValueError("review record exceeds size limit")
                payload = json.loads(self.rfile.read(length))
                c = cases[payload["id"]]
                if payload.get("cohort") != index["fingerprint"]:
                    raise ValueError("incompatible annotation session")
                if protocol_id:
                    if payload.get("protocol_sha256") != protocol_id:
                        raise ValueError("incompatible verification protocol")
                    if self.path == "/draft":
                        validate_draft(payload, c)
                    if c["protocol"] == protocols.INDEPENDENT and payload.get("rejected"):
                        raise ValueError("independent traces cannot reject candidates")
                if self.path == "/preview":
                    sid = c["id"]
                    slot = payload.get("slot")
                    path, _ = (
                        candidate_path(sid, slot, payload.get("parent")) if slot else (None, 0)
                    )
                    mask = rasterize(
                        payload["regions"],
                        size_for(sid),
                        read_mask(path) if path else None,
                        preview=True,
                    )
                    out = io.BytesIO()
                    Image.fromarray(mask).save(out, format="PNG")
                    self.reply(
                        canonical(
                            {
                                "png": base64.b64encode(out.getvalue()).decode("ascii"),
                                "pixels": int(mask.sum()),
                                "total": mask.size,
                            }
                        ).encode()
                    )
                    return
                if self.path == "/draft":
                    # Ignore stale autosaves from overlapping browser requests.
                    dest = drafts / (c["id"] + ".json")
                    with draft_lock:
                        old = json.loads(dest.read_text()) if dest.exists() else {}
                        if payload.get("revision", 0) >= old.get("revision", 0):
                            with tempfile.NamedTemporaryFile(
                                mode="w", dir=drafts, delete=False
                            ) as f:
                                f.write(canonical(payload))
                            os.replace(f.name, dest)
                else:
                    slot = payload.get("slot")
                    path, pixels = (
                        candidate_path(c["id"], slot, payload.get("parent")) if slot else (None, 0)
                    )
                    if slot in payload.get("rejected", []) and not payload["regions"]:
                        raise ValueError("rejected candidate requires correction")
                    if path and not pixels:
                        raise ValueError("empty candidate cannot be accepted")
                    payload["candidate"] = (
                        (
                            "reviewed_reference"
                            if slot == "reviewed"
                            else order(c["id"])[ord(slot) - 65]
                        )
                        if path
                        else None
                    )
                    confirm(
                        refroot / c["id"], c, index["fingerprint"], size_for(c["id"]), payload, path
                    )
                self.reply(b'{"saved":true}')
            except (KeyError, TypeError, ValueError, OSError) as exc:
                self.reply(canonical({"error": str(exc)}).encode(), status=400)

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        server.authority = f"127.0.0.1:{server.server_port}"
        print("Open http://" + server.authority + " on this workstation.", flush=True)
        server.serve_forever()

"""Headless Chrome interaction test. Writes only to a temporary synthetic collection."""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from src.schema import file_hash
from src.segmentation import review
from src.segmentation.benchmark import METHODS, recipe
from src.segmentation.cohort import comparison_image, oriented


def fixture(root):
    (root / "tools").mkdir(exist_ok=True)
    shutil.copyfile(Path(__file__).with_name("annotate.html"), root / "tools/annotate.html")
    cases = []
    pool = {}
    for n, role in enumerate(("tune", "tune", "verify")):
        sid = f"sample{n}"
        path = root / "data/raw" / (sid + ".jpg")
        path.parent.mkdir(parents=True, exist_ok=True)
        rgb = np.full((90, 140, 3), 40, np.uint8)
        rgb[15:50, 30:90] = [210, 50, 70]
        exif = Image.Exif()
        exif[274] = 6
        if not path.exists():
            Image.fromarray(rgb).save(path, exif=exif)
        sha = file_hash(path)
        row = {"raw_root": "data/raw", "relative_path": path.name, "sha256": sha}
        pool[sid] = row
        cases.append({"id": sid, "role": role, "raw_sha256": sha, "joint": 0})
        view = comparison_image(oriented(root, row))
        assert view.size == (90, 140)
        mask = np.asarray(view)[:, :, 0] > 150
        d = root / "predictions" / recipe() / sid
        if not d.exists():
            d.mkdir(parents=True)
            methods = {}
            for m in METHODS:
                Image.fromarray(mask).save(d / (m + ".png"))
                Image.fromarray(~mask).save(d / (m + "-bg.png"))
                methods[m] = {
                    "pixels": int(mask.sum()),
                    "mask_sha": file_hash(d / (m + ".png")),
                    "bg_sha": file_hash(d / (m + "-bg.png")),
                }
            (d / "meta.json").write_text(
                json.dumps(
                    {
                        "id": sid,
                        "sha": sha,
                        "cohort": "synthetic",
                        "size": view.size,
                        "recipe": recipe(),
                        "methods": methods,
                    }
                )
            )
    with patch.object(
        review, "cohort", return_value=(pool, {"cases": cases, "fingerprint": "synthetic"}, root)
    ):
        review.serve(root, 0)


@contextmanager
def server(root, synthetic=True):
    cmd = (
        [sys.executable, str(Path(__file__).resolve()), "--fixture-server", str(root)]
        if synthetic
        else [
            sys.executable,
            str(Path(__file__).with_name("annotate.py").resolve()),
            "--root",
            str(root),
            "--port",
            "0",
        ]
    )
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True)
    try:
        line = proc.stdout.readline()
        if not line.startswith("Open "):
            raise RuntimeError("review server failed to start")
        yield line.split()[1]
    finally:
        proc.terminate()
        proc.wait(timeout=10)


@contextmanager
def browser(profile):
    import websocket

    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    if not chrome:
        raise RuntimeError("Chrome or Chromium required")
    with open(profile.parent / "chrome.log", "a") as log:
        process = subprocess.Popen(
            [
                chrome,
                "--headless=new",
                "--disable-gpu",
                "--disable-background-networking",
                "--disable-dev-shm-usage",
                "--no-first-run",
                "--remote-debugging-port=0",
                "--user-data-dir=" + str(profile),
                "about:blank",
            ],
            stdout=log,
            stderr=log,
        )
        try:
            active = profile / "DevToolsActivePort"
            for _ in range(150):
                if active.exists():
                    break
                if process.poll() is not None:
                    raise RuntimeError((profile.parent / "chrome.log").read_text()[-1500:])
                time.sleep(0.1)
            port = active.read_text().splitlines()[0]
            tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list"))
            ws = websocket.create_connection(
                next(t["webSocketDebuggerUrl"] for t in tabs if t["type"] == "page"),
                suppress_origin=True,
                timeout=20,
            )

            def command(method, params):
                ws.send(json.dumps({"id": 1, "method": method, "params": params}))
                while True:
                    response = json.loads(ws.recv())
                    if response.get("id") == 1:
                        break
                if "error" in response:
                    raise RuntimeError(str(response["error"]))
                return response["result"]

            def evaluate(js):
                result = command(
                    "Runtime.evaluate",
                    {"expression": js, "returnByValue": True, "awaitPromise": True},
                )
                if "exceptionDetails" in result:
                    raise RuntimeError(str(result["exceptionDetails"]))
                return result["result"].get("value")

            def click(x, y):
                for event, buttons in (("mousePressed", 1), ("mouseReleased", 0)):
                    command(
                        "Input.dispatchMouseEvent",
                        {
                            "type": event,
                            "x": x,
                            "y": y,
                            "button": "left",
                            "buttons": buttons,
                            "clickCount": 1,
                        },
                    )

            def pan(x, y):
                for event, shift in (
                    ("mousePressed", 0),
                    ("mouseMoved", -40),
                    ("mouseReleased", -40),
                ):
                    command(
                        "Input.dispatchMouseEvent",
                        {
                            "type": event,
                            "x": x,
                            "y": y + shift,
                            "button": "left",
                            "buttons": 0 if event == "mouseReleased" else 1,
                            "modifiers": 8,
                        },
                    )

            evaluate.pan = pan
            evaluate.click = click
            yield evaluate
            ws.close()
        finally:
            process.terminate()
            process.wait(timeout=10)


def until(ev, js):
    for _ in range(150):
        if ev(js):
            return
        time.sleep(0.1)
    raise AssertionError(js)


def navigate(ev, url):
    ev("location.href=" + json.dumps(url))
    until(ev, "typeof ready!=='undefined' && ready && proposalReady")


def test(root, development):
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        fixtures = tmp / "fixture"
        fixtures.mkdir()
        with server(fixtures) as url, browser(tmp / "browser") as ev:
            navigate(ev, url)
            assert ev("w===90 && h===140 && choices.length===5")
            # Compare rasterized candidate coverage against the red specimen in the oriented original.
            assert ev(
                """(async()=>{let pixels=async id=>{let i=new Image();i.src=el(id).getAttribute('href');await i.decode();let c=document.createElement('canvas');c.width=w;c.height=h;let ctx=c.getContext('2d');ctx.drawImage(i,0,0,w,h);return ctx.getImageData(0,0,w,h).data};let a=await pixels('photo'),b=await pixels('base');for(let i=0;i<a.length;i+=4){if((a[i]>150)!=(b[i]>0))return false}return true})()"""
            )
            key = (
                "k=>document.body.dispatchEvent(new KeyboardEvent('keydown',{key:k,bubbles:true}))"
            )
            ev(f"window.press={key};press(']')")
            until(ev, "proposalReady && state.slot==='B'")
            ev(
                "press('r');press('z');press('v');el('zoom').value=4;el('zoom').onchange();el('boundary').click();el('opacity').value='.7';el('opacity').oninput()"
            )
            assert ev(
                "state.slot==='B' && !el('visible').checked && el('paint').getAttribute('filter')==='url(#edge)'"
            )
            ev(
                "press('v');el('who').value='synthetic reviewer';el('who').oninput();el('mode').value='include';el('mode').onchange()"
            )
            # Use pointer events at screen coordinates calculated from original-image coordinates.
            x, y = ev(
                "(()=>{let r=el('stage').getBoundingClientRect();return [r.left+40,r.top+80]})()"
            )
            ev.pan(x, y)
            assert ev("el('stage').scrollTop>0 && state.points.length===0")
            ev("el('zoom').value=1;zoom()")
            for x, y in ((0.2, 0.3), (0.3, 0.3), (0.25, 0.4)):
                coords = ev(
                    f"(()=>{{let p=new DOMPoint({x}*w,{y}*h).matrixTransform(el('svg').getScreenCTM());return [p.x,p.y]}})()"
                )
                ev.click(*coords)
            assert ev("state.points.length===3")
            ev("press('c')")
            until(ev, "state.regions.length===1 && el('draft').textContent==='Draft saved locally'")
            ev("press('n')")
            until(ev, "ready && current.id==='sample1'")
        with server(fixtures) as url, browser(tmp / "restored-browser") as ev:
            navigate(ev, url)
            assert ev("state.regions.length===1 && current.id==='sample0'")
            ev("el('who').value='synthetic reviewer';el('who').oninput();el('save').click()")
            until(ev, "ready && current.id==='sample1'")
            ev("el('jump').value='sample0';el('jump').onchange()")
            until(ev, "ready && current.id==='sample0' && parentReview && proposalReady")
            assert ev("state.slot==='reviewed'")
            ev("el('save').click()")
            until(ev, "ready && current.id==='sample1'")
            assert (fixtures / "references/sample0/revisions/00000001/review.json").is_file()
            ev("el('role').value='verify';el('role').onchange()")
            until(ev, "ready && current.role==='verify'")
            ev("location.reload()")
            until(
                ev, "typeof ready!=='undefined' && ready && el('who').value==='synthetic reviewer'"
            )
            # Exercise error paths only inside the temporary fixture.
            for source in (fixtures / "predictions" / recipe() / "sample1").glob("*.png"):
                if not source.name.endswith("-bg.png"):
                    source.unlink()
            ev("el('role').value='tune';el('role').onchange()")
            until(ev, "ready && current.id==='sample1' && choices.length===0")
            assert ev("el('status').textContent.includes('Unavailable candidate')")
            ev("el('save').click()")
            assert not (fixtures / "references/sample1/review.json").exists()
            (fixtures / "data/raw/sample2.jpg").unlink()
            ev("el('role').value='verify';el('role').onchange()")
            until(ev, "!ready && el('status').textContent.includes('unavailable')")
        if development:
            with server(root, False) as url, browser(tmp / "development-browser") as ev:
                navigate(ev, url)
                assert ev("current.role==='tune' && w>0 && h>0 && choices.length>0")
                print(
                    json.dumps(ev("({development:current.id,size:[w,h],available:choices.length})"))
                )
                ev("el('role').value='verify';el('role').onchange()")
                until(ev, "ready && current.role==='verify' && proposalReady")
                print(
                    json.dumps(ev("({development:current.id,size:[w,h],available:choices.length})"))
                )
    print("Browser review checks passed.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fixture-server", type=Path)
    p.add_argument("--root", type=Path, default=Path.cwd())
    p.add_argument("--read-development", action="store_true")
    a = p.parse_args()
    if a.fixture_server:
        fixture(a.fixture_server)
    else:
        test(a.root.resolve(), a.read_development)

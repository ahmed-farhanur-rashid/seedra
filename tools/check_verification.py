"""Read-only Chrome preflight of the locked queues before human verification starts."""

import argparse
import base64
import json
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from check_annotation import browser, navigate, server, until
from PIL import Image

from seedra.schema import fingerprint
from seedra.segmentation import benchmark, candidates, protocols
from seedra.segmentation.cohort import cohort


def masks(base, recipe, case, cohort_id, variants):
    sid = case["id"]
    folder = base / "predictions" / recipe / sid
    meta = benchmark.checked_prediction(folder, case["raw_sha256"])
    assert meta["id"] == sid and meta["cohort"] == cohort_id
    result = []
    for name, info in meta["methods"].items():
        result.append((folder / (name + ".png"), info["pixels"], info["mask_sha"]))
    for variant in variants:
        dest, record = candidates.checked(base, recipe, variant, case, cohort_id)
        assert record["device"] == "cuda"
        if variant.model == "cascade":
            assert record["source_meta"] == fingerprint(meta)
            for parent, provenance in record["parents"].items():
                cfg = next(v for v in variants if v.name == parent)
                source = candidates.directory(base, recipe, cfg, sid)
                assert source.parent.name == provenance["directory"]
                assert (
                    fingerprint(json.loads((source / "meta.json").read_text()))
                    == provenance["meta"]
                )
        result.append((dest / "mask.png", record["pixels"], record["files"]["mask.png"]))
    for path, pixels, _ in result:
        with Image.open(path) as image:
            assert image.size == tuple(meta["size"]) and image.mode == "1"
            assert image.histogram()[255] == pixels
    return meta["size"], result


# Test the actual overlay decoding path, without triggering editing or draft writes.
CHECK_OVERLAYS = """(async()=>{
    const hashes=[];
    for(const slot of choices){
        state.slot=slot;
        el('candidate').value=slot;
        await refreshMask();
        if(!proposalReady || !maskValid)throw Error('overlay failed');
        const src=el('base').getAttribute('href');
        if(src!=='/mask/'+current.id+'/'+slot)throw Error('wrong mask URL');
        const data=await (await fetch(src)).arrayBuffer();
        const hash=await crypto.subtle.digest('SHA-256',data);
        hashes.push([...new Uint8Array(hash)].map(x=>x.toString(16).padStart(2,'0')).join(''));
    }
    return hashes;
})()"""


def check(root, workers):
    pool, index, base = cohort(root)
    protocol = protocols.locked_protocol(root, index, base)
    queues = protocol["queues"]
    cases = {c["id"]: c for c in index["cases"] if c["role"] == "verify"}
    variants = candidates.plan(root).candidates
    version = benchmark.recipe()
    assert all(
        not (base / "references" / i / "review.json").exists()
        and not (base / "drafts" / (i + ".json")).exists()
        for i in cases
    ), "Run before annotation"
    with tempfile.TemporaryDirectory() as tmp, server(root, False, verification=True) as url:

        def batch(worker):
            profile = Path(tmp) / str(worker)
            profile.mkdir()
            counts = Counter()
            with browser(profile / "browser") as ev:
                # Decode independent candidates in a detached image on about:blank.
                # Never send them to the review page or expose a preview to the reviewer.
                for sid in queues["independent"][worker::workers]:
                    size, records = masks(base, version, cases[sid], index["fingerprint"], variants)
                    pngs = [base64.b64encode(p.read_bytes()).decode() for p, _, _ in records]
                    shapes = ev(
                        """Promise.all("""
                        + json.dumps(pngs)
                        + """.map(async png=>{
                        const i=new Image(); i.src="data:image/png;base64,"+png;
                        await i.decode();return [i.naturalWidth,i.naturalHeight]}))"""
                    )
                    assert shapes == [size] * len(records)
                    counts["independent_pngs"] += len(records)
                    counts["independent_nonempty"] += sum(n > 0 for _, n, _ in records)
                navigate(ev, url)
                assert ev("queue.protocol_sha256") == fingerprint(protocol)
                assert ev('queue.cases.every(c=>c.role==="verify" && !("joint" in c))')
                assert ev('el("role").value==="independent"')
                for group, ids in queues.items():
                    for number, sid in enumerate(ids[worker::workers], 1):
                        ev(
                            "el('role').value="
                            + json.dumps(group)
                            + ";openCase("
                            + json.dumps(sid)
                            + ")"
                        )
                        until(ev, "ready&&proposalReady")
                        assert ev("current.id") == sid
                        assert ev("[w,h]") == [int(pool[sid]["width"]), int(pool[sid]["height"])]
                        assert ev("el('photo').getAttribute('href').endsWith('/image/'+current.id)")
                        if group == "independent":
                            ev.press("]")
                            assert ev(
                                "!choices.length && !state.slot && el('candidate').disabled && !el('base').hasAttribute('href')"
                            )
                            assert ev("fetch('/mask/'+current.id+'/A').then(r=>r.status)") in (
                                403,
                                404,
                            )
                        else:
                            _, records = masks(
                                base, version, cases[sid], index["fingerprint"], variants
                            )
                            expected = Counter(h for _, pixels, h in records if pixels)
                            assert expected and ev("choices.every(s=>/^[A-Z]$/.test(s))")
                            assert Counter(ev(CHECK_OVERLAYS)) == expected
                            counts["assisted_pngs"] += len(records)
                            counts["assisted_nonempty"] += sum(expected.values())
                        counts[group] += 1
                        if number % 10 == 0:
                            print(f"Worker {worker + 1} · {group} · {number}", flush=True)
            return counts

        with ThreadPoolExecutor(max_workers=workers) as executor:
            counts = sum(executor.map(batch, range(workers)), Counter())
    assert all(counts[g] == len(ids) for g, ids in queues.items())
    assert all(
        not (base / "references" / i / "review.json").exists()
        and not (base / "drafts" / (i + ".json")).exists()
        for i in cases
    )
    return dict(protocol=fingerprint(protocol), **counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    args = parser.parse_args()
    print(json.dumps(check(args.root.resolve(), args.workers), sort_keys=True))

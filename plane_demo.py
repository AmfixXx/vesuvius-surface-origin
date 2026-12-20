"""Reproduce the out-of-sample plane comparison on public surface predictions."""
from __future__ import annotations

import argparse
import contextlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from numcodecs import blosc
import tifffile

import mesh_demo as demo
import surface_view as view
from surface_view import need, encode, sha


def get_array(client, entry, document, key, digest):
    width = json.loads(document)["chunks"][0]
    chunk, _ = client.get(entry["key"], key, limit=width**3+128)
    need(chunk is not None and sha(chunk) == digest, f"Changed test input at {key}")
    buf = np.empty((width,)*3, np.uint8)
    blosc.decompress(chunk, buf)
    return buf


def disjoint(entry, start, n):
    width = n if view.version(entry["key"]) == 2 else 64
    for level, record in entry["evidence"].items():
        if int(level) > 4:
            continue
        step = 2 ** (int(level)-1) * width
        for row in record["samples"]:
            low = np.array(row["block"])*step
            need(any((low+step+8 <= start) | (low >= start+n+8)), "Field intersects a decision block")


def plate(mesh, start, n, level, axis, centre):
    d = 2**level
    size = n//d - 2
    v, u = np.indices((size+1, size+1), dtype=np.float32)
    coords = [v+.5, u+.5]
    coords.insert(axis, np.full_like(u, n//(2*d)))
    offset = (d-1)/2 if centre else 0
    mesh.mkdir(parents=True, exist_ok=False)
    grid = []
    for c, base, q in zip("zyx", start, coords):
        values = (base + d*q + offset).astype("f")
        tifffile.imwrite(mesh/f"{c}.tif", values, metadata=None)
        grid.append([float(values.min()), float(values.max())])
    tifffile.imwrite(mesh/"mask.tif", np.full_like(u, 255, dtype=np.uint8), metadata=None)
    meta = dict(format="tifxyz", type="seg", scale=[1/d]*2, uuid="plane",
                bbox=np.array(grid[::-1]).T.tolist())
    demo.write(mesh/"meta.json", encode(meta))
    return size


def field(selection, task, executable, dest):
    base = task["id"]
    groups = []
    for v in task["versions"]:
        entry = selection[f"{base}-v{v}"]
        with contextlib.closing(view.Public()) as client:
            docs, arrays, raw = view.verify(entry, client)
        groups.append((entry, docs, arrays, raw))
    src, docs2, layout, _ = groups[0]
    need(view.version(src["key"]) == 2, "Reference must use v2")
    n = layout[0][1]
    anchor = np.array(task["index_zyx"])
    start = n * anchor
    checks = []
    comparisons = []
    for e, _, _, _ in groups:
        disjoint(e, start, n)
    with contextlib.closing(view.Public()) as client:
        def array(level):
            block = anchor//(2**level)
            path = str(level) + "/" + "/".join(str(j) for j in block)
            return get_array(client, src, docs2[view.block_doc(2, level)], path, task["sha256"][path])
        native = array(0)
        for g, axis in enumerate((2, 0, 1), 1):
            d = 2**g
            w = n//d
            lo = start//d % n
            stored = array(g)[tuple(slice(b, b+w) for b in lo)]
            a = native[::d, ::d, ::d]
            b = native.reshape(w,d,w,d,w,d).max(axis=(1,3,5))
            dx, dy = int(np.sum(a != stored)), int(np.sum(b != stored))
            need((dx == 0) != (dy == 0), "Ambiguous or mixed reference field")
            rule = "stride" if dx == 0 else "max"
            need(rule == task["rule"], "Different rule on the new field")
            checks.append(dict(level=g, n=int(stored.size), against_stride=dx, against_max=dy))
            mesh = dest/f"g{g}"/"plane.tifxyz"
            side = plate(mesh, start, n, g, axis, rule == "max")
            ref = np.take(stored, w//2, axis)[1:-1,1:-1]
            tifffile.imwrite(mesh.parent/"reference.tif", ref, metadata=None)
            for entry, docs, arrays, raw in groups:
                v = view.version(entry["key"])
                doc = view.document(v)
                need(entry["rule"] == rule, "Selected placement is wrong")
                options = {"published":{**docs, doc:raw}, "view":docs}
                if rule == "max":
                    options["forced"] = {**docs, doc:view.corrected(raw, v, "stride")}
                outcome = dict(id=entry["id"], level=g, direction="zyx"[axis], modes={})
                for label, files in options.items():
                    tag = label+str(v)
                    with view.serve(entry["key"], files, arrays) as url:
                        result, _ = demo.render(executable, mesh, url, dest/"state"/tag,
                                                mesh.parent/tag, 1./d, (0,0), g, side)
                    metrics = demo.compare(result, ref, np.ones_like(ref, bool))
                    outcome["modes"][label] = metrics
                print(entry["id"], "L"+str(g), outcome["modes"]["published"]["different"],
                      "->", outcome["modes"]["view"]["different"], flush=True)
                comparisons.append(outcome)
    return dict(id=base, volumes=checks, planes=comparisons)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--renderer", type=Path, required=True, help="Local vc_render_tifxyz executable")
    parser.add_argument("--out", type=Path, required=True, help="A new folder")
    parser.add_argument("--index", type=Path, default=view.CAT)
    parser.add_argument("--case", default="all", help="One product ID without -v2 or -v3")
    opt = parser.parse_args()
    target = opt.out.resolve()
    target.mkdir(parents=True, exist_ok=False)
    renderer = opt.renderer.resolve(strict=True)
    need(renderer.is_file(), "Missing renderer")
    entries = view.catalog(opt.index)
    tasks = json.loads(Path(__file__).with_name("planes.json").read_bytes())
    blosc.set_nthreads(1)
    t = time.monotonic()
    fields = []
    for i, task in enumerate(tasks):
        if opt.case in ("all",task["id"]):
            item = field(entries, task, renderer, target/str(i))
            demo.write(target/str(i)/"results.json", encode(item))
            fields.append(item)
    need(fields, "Unknown case")
    rows = [r for f in fields for r in f["planes"]]
    totals = dict(planes=len(rows), evaluated=sum(r["modes"]["view"]["valid"] for r in rows),
                  published=sum(r["modes"]["published"]["different"] for r in rows),
                  verified=sum(r["modes"]["view"]["different"] for r in rows),
                  forced_zero=sum(r["modes"].get("forced", r["modes"]["view"])["different"] for r in rows))
    demo.write(target/"results.json", encode(dict(renderer_sha256=demo.file_digest(renderer), fields=fields,
                                                seconds=time.monotonic()-t, totals=totals)))
    print(json.dumps(totals))
    if totals["verified"]:
        raise Refused("The verified result did not match the direct reference. Inspect the saved data.")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, TypeError, IndexError, OSError) as exc:
        sys.exit(f"Stopped: {exc}")

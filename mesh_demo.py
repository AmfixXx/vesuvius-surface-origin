"""Sample public curved sheets with the official renderer and an independent NumPy reference."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import http.client
import itertools
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from numcodecs import blosc
import tifffile

import surface_view as view
from surface_view import HOST, Public, Refused, encode, need, sha


# These two existing transformed meshes target the catalog's actual 9.362 um scans.
# The same PHerc. 139 segment is sampled on two different prediction products.
MESHES = {
    "211": "PHerc0211/segments/20261028201525-crop1711-lines123-v9/mesh/20261028201525-on-20250821151803-9.362um.tifxyz/",
    "139": "PHerc0139/segments/20260311000000-w023_202603112281/mesh/20260311000000-on-20250728140407-9.362um-t2.tifxyz/",
}
TASKS = {
    "211": ("211", "PHerc0211-20250821151803-m7", "stride"),
    "139": ("139", "PHerc0139-20250728140407-m7", "stride"),
    "139max": ("139", "PHerc0139-20250728140407-legacy", "max"),
}
SIDE = 64
LEVELS = (2, 3)


def file_digest(p):
    with p.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(data)


def fetch_mesh(name, path, pins):
    """Only these public URLs. No user credentials, no redirects and no overwrites."""
    for rel in ("x.tif", "y.tif", "z.tif", "meta.json"):
        with contextlib.closing(http.client.HTTPSConnection(HOST, timeout=30)) as client:
            client.request("GET", "/" + MESHES[name] + rel)
            r = client.getresponse()
            need(r.status == 200 and int(r.getheader("Content-Length")) < 8e6, "Unexpected mesh response")
            data = r.read()
            need(sha(data) == pins[name][rel], "Public mesh changed")
            write(path / rel, data)


def vertices(path):
    meta = json.loads((path / "meta.json").read_bytes())
    scale = meta["scale"]
    need(meta["format"] == "tifxyz" and meta["type"] == "seg" and .01 <= scale[0] == scale[1] < 1, "Unknown mesh scale")
    xyz = np.stack([tifffile.imread(path / (c+".tif")) for c in "xyz"], axis=-1)
    need(xyz.dtype == np.float32 and xyz.ndim == 3, "Expected 3 float32 images")
    valid = np.isfinite(xyz).all(axis=2) & (xyz[:, :, 0] != -1)
    need(np.all(xyz[~valid] == -1) and np.all(xyz[valid] >= 0), "Unexpected missing-vertex pattern")
    need(np.allclose(np.array([xyz[valid].min(0), xyz[valid].max(0)]), meta["bbox"], rtol=0, atol=.005),
         "Wrong mesh coordinate system")
    spacings = []
    for axis in (0, 1):
        mask = np.diff(valid.astype(int), axis=axis) == 0
        dist = np.linalg.norm(np.diff(xyz, axis=axis), axis=-1)
        median = float(np.median(dist[mask & (dist > 0)]))
        need(abs(median * scale[axis] - 1.) <= .1, "Scale mismatch")
        spacings.append(median)
    return xyz, valid, float(scale[0]), spacings


def centres(xyz, valid, side):
    # At --scale = mesh scale * level stride there is one pixel per grid interval.
    # QuadSurface places its origin at count/2; the canvas uses (count-1)/2.
    top, left = ((s - side) // 2 for s in valid.shape)
    need(top >= 1 and left >= 1, "Not enough mesh cells")
    q = xyz[top:top+side+1, left:left+side+1].astype(np.float64)
    v = valid[top:top+side+1, left:left+side+1]
    out = (q[:-1,:-1] + q[1:,:-1] + q[:-1,1:] + q[1:,1:]) / 4.
    ok = v[:-1,:-1] & v[1:,:-1] & v[:-1,1:] & v[1:,1:]
    return out, ok, (int(left), int(top))


def trilinear(zyx, mask, shape, width, read_block):
    """Compute each of the 8 weights in float64 without invoking VC3D or vc_reader."""
    xy = zyx[mask]
    lo = np.floor(xy).astype(np.int64)
    need(np.all(lo >= 0) and np.all(lo+1 < np.asarray(shape)), "Sample leaves volume")
    frac = xy - lo
    raw = np.zeros(len(xy), dtype=np.float64)
    grouped = {}
    for corner in itertools.product((0, 1), repeat=3):
        q = lo + corner
        w = np.where(corner, frac, 1-frac).prod(1)
        keys, inv = np.unique(q // width, axis=0, return_inverse=True)
        for j, key in enumerate(keys):
            idx = np.flatnonzero(inv.reshape(-1) == j)
            grouped.setdefault(tuple(int(i) for i in key), []).append((idx, q[idx] % width, w[idx]))
    for key, records in sorted(grouped.items()):
        chunk = read_block(key)
        need(chunk.shape == (width,)*3 and chunk.dtype == np.uint8, "Unexpected chunk")
        for idx, positions, w in records:
            raw[idx] += w * chunk[tuple(positions.T)]
    result = np.zeros(mask.shape, dtype=np.uint8)
    result[mask] = np.rint(raw).astype(np.uint8)
    return result


def reference(entry, docs, centres_xyz, ok, g, rule, cache=None):
    """The read path is v2 only, even when the comparison is with a live v3 view."""
    need(view.version(entry["key"]) == 2, "Reference requires v2")
    meta = json.loads(docs[f"{g}/.zarray"])
    width = meta["chunks"][0]
    records = {}
    with contextlib.closing(Public()) as client:
        def read_block(pos):
            rel = f"{g}/" + "/".join(map(str, pos))
            raw, h = client.get(entry["key"], rel, limit=width**3+128)
            need(raw is not None, f"Missing required data {rel}")
            need(16 <= len(raw) and int.from_bytes(raw[4:8], "little") == width**3, "Unexpected frame")
            if cache is not None:
                write(cache / rel, raw)
            records[rel] = dict(sha256=sha(raw), bytes=len(raw), etag=h["etag"])
            dest = np.empty((width,)*3, dtype=np.uint8)
            blosc.decompress(raw, dest)
            return dest
        d = 2**g
        offset = 0 if rule == "stride" else (d-1)/2
        coords = (centres_xyz[..., ::-1] - offset) / d
        expected = trilinear(coords, ok, meta["shape"], width, read_block)
    return expected, records


def render(cli, mesh, location, state, folder, scale, crop, g, side, timeout=180):
    # Do not let this comparison read saved credentials or touch the normal VC3D cache.
    env = {k:v for k,v in os.environ.items() if k.upper() in
           ("COMSPEC", "SYSTEMROOT", "WINDIR", "PROGRAMDATA", "PROCESSOR_ARCHITECTURE", "SYSTEMDRIVE",
            "NUMBER_OF_PROCESSORS", "LANG", "LC_ALL")}
    for p in ("home", "tmp", "data", "cache"):
        (state/p).mkdir(parents=True, exist_ok=True)
    env.update(HOME=str(state/"home"), USERPROFILE=str(state/"home"), XDG_CACHE_HOME=str(state/"cache"),
               LOCALAPPDATA=str(state/"data"), APPDATA=str(state/"data"), TEMP=str(state/"tmp"),
               TMP=str(state/"tmp"), TMPDIR=str(state/"tmp"), OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")
    env["PATH"] = str(cli.parent)+os.pathsep+(os.path.join(env["SYSTEMROOT"], "System32") if os.name == "nt" else os.defpath)
    args = ["--volume",location,"--segmentation",str(mesh),"--group-idx",str(g),"--scale",str(scale * 2**g),
            "--num-slices","1","--surface-interpolation","linear","--cache-gb","0","--crop-x",str(crop[0]),
            "--crop-y",str(crop[1]),"--crop-width",str(side),"--crop-height",str(side),"--tif-output",str(folder)]
    need(not folder.exists(), "Use a fresh destination")
    folder.parent.mkdir(exist_ok=True, parents=True)
    t = time.monotonic()
    proc = subprocess.run([str(cli), *args], env=env, cwd=cli.parent, timeout=timeout, capture_output=True,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    log = proc.stdout + b"\n" + proc.stderr
    write(folder.with_suffix(".log"), log)
    need(proc.returncode == 0, f"Renderer exited {proc.returncode}. Inspect the local log.")
    f = folder/"00.tif"
    image = tifffile.imread(f)
    need(image.dtype == np.uint8 and image.shape == (side, side), "Unexpected render dimensions")
    return image, dict(seconds=time.monotonic()-t, returncode=proc.returncode, log=sha(log), sha256=file_digest(f),
                       flags=args[4:-2])


def compare(img, ref, ok):
    a, b = img[ok].astype(int), ref[ok].astype(int)
    d = np.abs(a-b)
    return dict(valid=int(len(d)), invalid=int((~ok).sum()), different=int(np.sum(d != 0)), over_one=int(np.sum(d > 1)),
                total_abs=int(d.sum()), mae=float(d.mean()), max_abs=int(d.max()), nonzero=int(np.sum(b>0)),
                lost=int(np.sum((a==0)&(b!=0))), extra=int(np.sum((b==0)&(a!=0))),
                nonzero_off_mask=int(np.sum(img[~ok]>0)), raster=sha(img.tobytes()))

def test_task(name, index, renderer, mesh, dest, levels=LEVELS, cache=False, with_v3=True):
    """Sample an unchanged quadmesh on published and selected views of one or two original stores."""
    mesh_id, base, expected_rule = TASKS[name]
    xyz, mask, scale, spacing = vertices(mesh)
    samples, valid, crop = centres(xyz, mask, SIDE)
    dest.mkdir(parents=True, exist_ok=False)
    tifffile.imwrite(dest/"mask.tif", valid.astype("u1")*255, metadata=None)
    groups = {}
    versions = [2,3] if expected_rule == "stride" and with_v3 else [2]
    for v in versions:
        entry = index[f"{base}-v{v}"]
        with contextlib.closing(Public()) as client:
            docs, arrays, raw = view.verify(entry, client)
        need(entry["rule"] == expected_rule, "Placement differs from the independent expected rule")
        groups[v] = entry, docs, arrays, raw
    info = dict(id=name, mesh=MESHES[mesh_id], crop_xy=crop, vertices=list(mask.shape),
                spacing_yx=spacing, scale=scale, invalid_vertices=int((~mask).sum()), rule=expected_rule,
                mask_sha=file_digest(dest/"mask.tif"), levels=[])
    for g in levels:
        folder = dest/f"L{g}"
        folder.mkdir()
        entry, docs, _, raw = groups[2]
        ref, records = reference(entry, docs, samples, valid, g, expected_rule, dest/"source" if cache else None)
        tifffile.imwrite(folder/"reference.tif", ref, metadata=None)
        result = dict(level=g, reference=file_digest(folder/"reference.tif"), source=records, modes={})
        for v in versions:
            e, docs, arrays, raw = groups[v]
            modes = [("published", {**docs, view.document(v): raw}), ("view", docs)]
            if expected_rule == "max":
                modes.append(("forced", {**docs, view.document(v):view.corrected(raw, v, "stride")}))
            for label, meta in modes:
                tag = label + str(v)
                traffic = []
                with view.serve(e["key"], meta, arrays, observe=lambda k, r:traffic.append((k,r))) as url:
                    img, run = render(renderer, mesh, url, dest/"state"/tag, folder/tag, scale, crop, g, SIDE)
                metrics = compare(img, ref, valid)
                result["modes"][tag] = dict(metrics=metrics, run=run, reads=len(traffic),
                                            ranges=sum(r is not None for k,r in traffic))
                print(name, g, tag, "errors > 1:", metrics["over_one"], "/", metrics["valid"], flush=True)
        info["levels"].append(result)
        write(folder/"measurements.json", encode(result))
    write(dest/"results.json", encode(info))
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--renderer", required=True, type=Path, help="Local vc_render_tifxyz executable")
    parser.add_argument("--out", required=True, type=Path, help="A new folder for the files and comparison")
    parser.add_argument("--index", default=view.CAT, type=Path)
    parser.add_argument("--case", choices=(*TASKS.keys(), "all"), default="211")
    parser.add_argument("--include-v3", action="store_true", help="Also render v3 versions when available")
    opt = parser.parse_args()
    render_path = opt.renderer.resolve(strict=True)
    need(render_path.is_file(), "Missing renderer")
    entries = view.catalog(opt.index)
    paths = json.loads(Path(__file__).with_name("meshes.json").read_bytes())
    dest = opt.out.resolve()
    dest.mkdir(exist_ok=False, parents=True)
    blosc.set_nthreads(1)
    summary = {"renderer_sha256":file_digest(render_path), "tests":{}}
    for task in (list(TASKS) if opt.case=="all" else [opt.case]):
        name = TASKS[task][0]
        mesh = dest / (name+".tifxyz")
        if not mesh.exists():
            fetch_mesh(name, mesh, paths)
        summary["tests"][task] = test_task(task, entries, render_path, mesh, dest/task, with_v3=opt.include_v3)
    write(dest/"results.json", encode(summary))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, TypeError, IndexError, OSError, subprocess.SubprocessError, http.client.HTTPException) as exc:
        sys.exit(f"Stopped: {exc}")

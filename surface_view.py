"""Read existing public surface pyramids at their verified sample positions.

No cloud writes. Python >= 3.10, standard library. Run with --help.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import http.client
import http.server
import json
import os
import re
import socket
import sys
import threading
import time
from pathlib import Path

HOST = "vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"
ROOT = f"https://{HOST}/"
CAT = Path(__file__).with_name("origins.json")
SAFE = re.compile(r"PHerc[A-Za-z0-9._-]+/representations/predictions/surfaces/[A-Za-z0-9._-]+\.zarr/")
DIGEST = re.compile("[0-9a-f]{64}")
U = r"(?:0|[1-9][0-9]{0,6})"
PIECE = re.compile(rf"({U})/(c/)?({U})/({U})/({U})")
MAX_DOC = 2 ** 18


class Refused(ValueError):
    """Unsupported layout, inconsistent evidence or changed data."""


def need(check, message):
    if not check:
        raise Refused(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode(obj):
    return (json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode()


def validate_key(key):
    need(isinstance(key, str) and SAFE.fullmatch(key) and ".." not in key and len(key) <= 256, "Unsupported surface key")
    return key


def version(key):
    return 3 if validate_key(key).endswith(".vcd3d.zarr/") else 2


def document(v):
    return "zarr.json" if v == 3 else ".zattrs"


def block_doc(v, i):
    return f"{i}/zarr.json" if v == 3 else f"{i}/.zarray"


def group(raw, v):
    info = json.loads(raw)
    if v == 3:
        need(info.get("zarr_format") == 3 and info.get("node_type") == "group", "Not v3")
        need(not info.get("consolidated_metadata"), "Consolidated metadata needs a complete migration")
        info = info["attributes"]["ome"]
    need(len(info["multiscales"]) == 1, "Ambiguous scales")
    image = info["multiscales"][0]
    need([a.get("name") for a in image["axes"]] == list("zyx"), "Expected ZYX")
    need(all(a.get("type") == "space" for a in image["axes"]), "Non-spatial axes")
    need(not image.get("coordinateTransformations"), "Group transform already set")
    datasets = image["datasets"]
    need(2 <= len(datasets) <= 12, "Invalid level count")
    for i, d in enumerate(datasets):
        need(d["path"] == str(i), "Unexpected level name")
        need(d["coordinateTransformations"] == [{"type": "scale", "scale": [2**i] * 3}],
             f"Level {i} is not a scale-only, dyadic level. Keep the published metadata.")
    return datasets


def corrected(raw, v, rule):
    group(raw, v)
    need(rule in ("stride", "max"), "Insufficient evidence")
    if rule == "max":
        return raw
    info = json.loads(raw)
    ome = info["attributes"]["ome"] if v == 3 else info
    for ds in ome["multiscales"][0]["datasets"][1:]:
        ds["coordinateTransformations"].append({"type": "translation", "translation": [0., 0., 0.]})
    return encode(info)


def layout(raw, v):
    a = json.loads(raw)
    need(a["zarr_format"] == v and a["fill_value"] == 0, "Incompatible data layout")
    size = a["shape"]
    if v == 2:
        need(a["dtype"] == "|u1" and a["order"] == "C" and not a["filters"] and
             a["dimension_separator"] == "/" and a["compressor"]["id"] == "blosc", "Unsupported v2 array")
        outer = inner = a["chunks"]
    else:
        need(a["data_type"] == "uint8" and a["node_type"] == "array" and not a.get("storage_transformers"),
             "Unsupported v3 array")
        need(a["chunk_key_encoding"] == {"name": "default", "configuration": {"separator": "/"}}, "Keys")
        need(a["chunk_grid"]["name"] == "regular", "Non-regular grid")
        outer = a["chunk_grid"]["configuration"]["chunk_shape"]
        need(len(a["codecs"]) == 1 and a["codecs"][0]["name"] == "sharding_indexed", "Expected sharding")
        conf = a["codecs"][0]["configuration"]
        inner = conf["chunk_shape"]
        need(conf["index_location"] == "end" and conf["index_codecs"] == [
            {"name": "bytes", "configuration": {"endian": "little"}}, {"name": "crc32c"}], "Unsupported index")
        need(conf["codecs"] == [{"name": "bytes"}, {"name": "vc-delta3d",
             "configuration": {"predictor": "fast", "quant": 1}}], "Unsupported v3 frame")
    for triplet in (inner, outer, size):
        need(len(triplet) == 3 and all(type(n) is int and 0 < n <= 1000000 for n in triplet), "Invalid shape")
    need(len(set(inner)) == len(set(outer)) == 1 and outer[0] % inner[0] == 0 and
         16 <= inner[0] <= 256 and inner[0] % 2 == 0 and outer[0] <= 2048, "Unexpected block size")
    return (size, outer[0], inner[0])


class Public:
    """GET/HEAD only. No shell, proxy, user credentials, arbitrary hosts or redirects."""
    def __init__(self):
        self.conn = None
        self.nbytes = 0
        self.requests = 0

    def close(self):
        if self.conn is not None:
            self.conn.close()
            self.conn = None

    def get(self, key, rel, *, span=None, etag=None, limit=MAX_DOC, head=False):
        validate_key(key)
        need(re.fullmatch(r"[A-Za-z0-9_./-]{1,72}", rel) and ".." not in rel and not rel.startswith("/"), "Invalid object")
        headers = {"Accept-Encoding": "identity", "User-Agent": "surface-origin/1"}
        if span is not None:
            need(re.fullmatch(r"([0-9]{1,14})?-[0-9]{1,14}", span), "Bad byte range")
            headers["Range"] = "bytes=" + span
        if etag:
            need(re.fullmatch(r'"[0-9a-f]{32}(-[0-9]+)?"', etag), "Invalid ETag")
            headers["If-Match"] = etag
        for attempt in range(3):
            try:
                if self.conn is None:
                    self.conn = http.client.HTTPSConnection(HOST, timeout=25)
                self.requests += 1
                self.conn.request("HEAD" if head else "GET", "/" + key + rel, headers=headers)
                r = self.conn.getresponse()
                if r.status in (429, 500, 502, 503, 504):
                    raise OSError(f"S3 returned {r.status}")
                if r.status == 404:
                    body = r.read(8192)
                    need(head or b"<Code>NoSuchKey</Code>" in body, "Ambiguous 404")
                    return None, {}
                need(r.status == (206 if span else 200), f"Unexpected S3 status {r.status} for {rel}")
                length = int(r.getheader("Content-Length"))
                need(head or 0 < length <= limit, "Unexpected payload size")
                info = {k.lower(): v for k, v in r.getheaders() if k.lower() in ("etag", "content-range", "content-length")}
                data = r.read()
                need(len(data) == (0 if head else length), "Truncated download")
                if etag:
                    need(info.get("etag") == etag, "Changed object")
                if not span and not head and re.fullmatch(r'"[0-9a-f]{32}"', info.get("etag", "")):
                    need(hashlib.md5(data, usedforsecurity=False).hexdigest() == info["etag"][1:-1], "Different content")
                self.nbytes += len(data)
                return data, info
            except (OSError, http.client.HTTPException):
                self.close()
                if attempt == 2:
                    raise
                time.sleep(0.35 * 2**attempt)
            except Exception:
                self.close()
                raise


def metadata(client, key):
    v = version(key)
    root = document(v)
    def read(rel):
        raw, _ = client.get(key, rel)
        need(raw is not None, f"Missing {rel}")
        return raw
    data = {root: read(root)}
    if v == 2:
        data[".zgroup"] = read(".zgroup")
        need(json.loads(data[".zgroup"]) == {"zarr_format": 2}, "Not a v2 group")
        need(client.get(key, ".zmetadata", head=True)[0] is None, "Found consolidated metadata")
    levels = group(data[root], v)
    arrays = []
    for i in range(len(levels)):
        rel = block_doc(v, i)
        data[rel] = read(rel)
        arrays.append(layout(data[rel], v))
        if i:
            need(all(a // 2 <= b <= (a+1) // 2 for a, b in zip(arrays[i-1][0], arrays[i][0])), "Scale/shape mismatch")
    return data, arrays


def hashes(data):
    return {k: sha(b) for k, b in sorted(data.items())}


def check_evidence(entry, arrays, client):
    """Tie each decision to its sampled objects, including the Zarr v3 shards."""
    v = version(entry["key"])
    rule = entry["rule"]
    proof = entry["evidence"]
    need(rule in ("stride", "max"), "Unknown reduction rule")
    need(set(proof) == {str(j) for j in range(1, len(arrays))}, "Unverified levels")
    paths = set()
    alternatives = {"stride", "max", "mean_floor", "mean_rounded"} | {f"phase_{j:03b}" for j in range(1, 8)}
    for k, ev in proof.items():
        g = int(k)
        need(ev["rule"] == rule and 1 <= len(ev["samples"]) <= 16, "Inconsistent evidence")
        totals = {alt: 0 for alt in alternatives}
        count = 0
        used = set()
        for row in ev["samples"]:
            n = row["examined"]
            need(type(n) is int and n > 0 and set(row["errors"]) == alternatives, "Incomplete evidence")
            need(DIGEST.fullmatch(row["fine_sha"]) and DIGEST.fullmatch(row["coarse_sha"]), "Invalid sample digest")
            for alt, val in row["errors"].items():
                need(type(val) is int and 0 <= val <= n, "Invalid comparison")
                totals[alt] += val
            count += n
            for i, block in ((g-1, row["block"]), (g, row["comparison"])):
                shape, outer, inner = arrays[i]
                need(len(block) == 3 and all(type(j) is int and 0 <= j * inner < dim for j, dim in zip(block, shape)),
                     "Sample outside store")
                loc = "/".join(str(j * inner // outer) for j in block)
                paths.add(str(i) + ("/c/" if v == 3 else "/") + loc)
            pos = tuple(row["block"])
            need(pos not in used and row["comparison"] == [j//2 for j in pos], "Incorrect sample pairing")
            used.add(pos)
        margin = min(totals[alt] for alt in totals if alt != rule)
        need(totals[rule] == 0 and margin == ev["min_contrast"] and margin >= 32 and count == ev["examined"],
             "Unsupported placement")
    need(paths <= set(entry["objects"]), "Missing version pins")
    need(len(entry["objects"]) <= 256, "Too many object pins")
    for rel, etag in entry["objects"].items():
        m = PIECE.fullmatch(rel)
        need(m and bool(m[2]) == (v == 3), "Unexpected key")
        need(re.fullmatch(r'"[0-9a-f]{32}(-[0-9]+)?"', etag), "Invalid version pin")
        _, info = client.get(entry["key"], rel, head=True)
        need(info.get("etag") == etag, f"Sample changed or missing at {rel}. Recheck the store.")


def verify(entry, client):
    key = validate_key(entry["key"])
    v = version(key)
    root = document(v)
    docs, arrays = metadata(client, key)
    need(hashes(docs) == entry["documents"], "Catalog metadata changed. Recheck this store first.")
    check_evidence(entry, arrays, client)
    rule = entry["rule"]
    result = {**docs, root: corrected(docs[root], v, rule)}
    need(sha(result[root]) == entry["out_sha"], "Unexpected replacement document")
    return result, arrays, docs[root]

class Local(http.server.ThreadingHTTPServer):
    allow_reuse_address = False
    request_queue_size = 32
    daemon_threads = True

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()

    def get_request(self):
        conn, peer = super().get_request()
        conn.settimeout(8)
        return conn, peer


class View(http.server.BaseHTTPRequestHandler):
    server_version = "SurfaceOrigin/1"
    sys_version = ""

    def log_message(self, fmt, *args):
        pass

    def do_GET(self):
        self.respond(False)

    def do_HEAD(self):
        self.respond(True)

    def respond(self, head):
        s = self.server
        if self.headers.get("Host") != s.authority or self.client_address[0] != "127.0.0.1":
            return self.send_error(403)
        if any(self.headers.get(h) for h in ("Authorization", "Proxy-Authorization", "Cookie", "Origin")):
            return self.send_error(403)
        if not self.path.startswith(s.prefix):
            return self.send_error(404)
        key = self.path[len(s.prefix):]
        if key in s.docs:
            data = s.docs[key]
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("ETag", '"' + sha(data) + '"')
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            if not head:
                self.wfile.write(data)
            return
        match = PIECE.fullmatch(key)
        if not match or bool(match[2]) != (s.version == 3):
            return self.send_error(404)
        level = int(match[1])
        if level >= len(s.arrays):
            return self.send_error(404)
        dims, size, _ = s.arrays[level]
        if any(int(match[j+3]) * size >= dim for j, dim in enumerate(dims)):
            return self.send_error(404)
        if s.observe is not None:
            s.observe(key, self.headers.get("Range"))
        # Redirect only a validated chunk key to the original public store.
        # libcurl follows GET with Range and If-Match, including sharded Zarr v3.
        self.send_response(307)
        self.send_header("Location", ROOT + s.key + key)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", "0")
        self.end_headers()


@contextlib.contextmanager
def serve(key, docs, arrays, port=None, observe=None):
    validate_key(key)
    if port is None:
        port = 80 if os.name == "nt" else 0
    need(0 <= port <= 65535, "Invalid port")
    # Identity includes the complete upstream key and all effective metadata.
    ident = sha(encode([key, hashes(docs)]))[:32]
    with Local(("127.0.0.1", port), View) as srv:
        srv.authority = "127.0.0.1" + ("" if srv.server_port == 80 else f":{srv.server_port}")
        srv.prefix = f"/o/{ident}.zarr/"
        srv.docs, srv.arrays, srv.version = docs, arrays, version(key)
        srv.key, srv.observe = key, observe
        th = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": .08}, daemon=True)
        th.start()
        try:
            yield f"http://{srv.authority}{srv.prefix[:-1]}"
        finally:
            srv.shutdown()
            th.join()


def catalog(path):
    res = json.loads(path.read_bytes())
    need(res["version"] == 1, "Unsupported index")
    items = {}
    seen = set()
    for entry in res["stores"]:
        key = validate_key(entry["key"])
        name = entry["id"]
        need(re.fullmatch(r"[a-zA-Z0-9._-]{1,64}", name) and name not in items and key not in seen,
             "Duplicate or invalid entry")
        need(entry["rule"] in ("max", "stride") and DIGEST.fullmatch(entry["out_sha"]), "Invalid entry")
        items[name] = entry
        seen.add(key)
    return items


def export(entry, docs, original, path):
    key = entry["key"]
    doc = document(version(key))
    path.mkdir(exist_ok=False, parents=True)
    for folder, data in [("before", original), ("after", docs[doc])]:
        (path / folder).mkdir()
        (path / folder / doc).write_bytes(data)
    note = {"object": ROOT + key + doc, "rule": entry["rule"], "change": original != docs[doc],
            "before": sha(original), "after": sha(docs[doc]), "preconditions": entry["documents"]}
    (path / "checks.json").write_bytes(encode(note))
    return note


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=CAT, help="Local verified index")
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("list", help="List supported catalog products")
    for choice, desc in (("serve", "Open a local read-only metadata view for VC3D"),
                         ("export", "Write a metadata-only review bundle to a new folder"),
                         ("check", "Check the live documents against the verified index")):
        task = actions.add_parser(choice, help=desc)
        task.add_argument("id", help="Identifier shown by list")
        if choice == "serve":
            task.add_argument("--port", type=int, help="Loopback port. Omit for unpatched Windows VC3D.")
        if choice == "export":
            task.add_argument("folder", type=Path)
    opt = parser.parse_args()
    items = catalog(opt.index)
    if opt.action == "list":
        for name, entry in sorted(items.items()):
            print(name, entry["rule"], entry["key"], sep="\t")
        return
    need(opt.id in items, "Unknown product. Use list for verified IDs.")
    entry = items[opt.id]
    with contextlib.closing(Public()) as client:
        docs, arrays, original = verify(entry, client)
    print("Source:", ROOT + entry["key"], file=sys.stderr)
    print("Placement:", "first sample" if entry["rule"] == "stride" else "keep block centres", file=sys.stderr)
    if opt.action == "check":
        print(entry["out_sha"])
    if opt.action == "export":
        print(json.dumps(export(entry, docs, original, opt.folder), indent=2))
    if opt.action == "serve":
        print("Use this URL as a remote volume. Keep this window open. Ctrl+C stops the local view.", file=sys.stderr)
        with serve(entry["key"], docs, arrays, opt.port) as url:
            print(url, flush=True)
            threading.Event().wait()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (ValueError, KeyError, TypeError, IndexError, OSError, http.client.HTTPException) as exc:
        sys.exit(f"Stopped: {exc}")

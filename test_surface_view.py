"""Offline checks with artificial data. No cloud requests."""
import copy
import http.client
import json
import struct
import tempfile
import unittest
from pathlib import Path

import google_crc32c
import numpy as np
from numcodecs import Blosc
from vc_delta3d import Delta3D

import certify as c
import surface_view as v


class Fixture:
    """A synthetic 64³ store with two dyadic levels, served entirely from memory."""
    def __init__(self, ver, mode):
        self.key = "PHercTest/representations/predictions/surfaces/qa" + (".vcd3d" if ver == 3 else "") + ".zarr/"
        self.files = {}
        self.nbytes = 0
        self.requested = []
        self.tag = '"' + "f"*32 + '"'
        axes = [dict(type="space", name=n) for n in "zyx"]
        ds = [dict(path=str(i), coordinateTransformations=[dict(type="scale", scale=[2**i]*3)]) for i in range(2)]
        base = dict(multiscales=[dict(axes=axes, datasets=ds)])
        if ver == 2:
            self.files[".zgroup"] = v.encode(dict(zarr_format=2))
            self.files[".zattrs"] = v.encode(base)
        else:
            self.files["zarr.json"] = v.encode(dict(zarr_format=3, node_type="group", attributes=dict(ome=base)))
        x = np.random.default_rng(42).integers(0, 256, (64,)*3, dtype=np.uint8)
        x[x < 128] = 0
        if mode == "empty":
            x[:] = 0
        r = x.reshape(32, 2, 32, 2, 32, 2)
        y = x[::2, ::2, ::2].copy()
        if mode == "max":
            y = r.max((1, 3, 5))
        if mode == "mean":
            y = np.rint(r.mean((1, 3, 5))).astype("u1")
        if mode == "shift":
            y = x[::2, 1::2, ::2]
        if mode == "mixed":
            y[:16] = r.max((1, 3, 5))[:16]
        for i, a in enumerate((x, y)):
            buf = np.zeros_like(x)
            buf[:len(a), :len(a), :len(a)] = a
            common = dict(shape=list(a.shape), fill_value=0, zarr_format=ver)
            if ver == 2:
                self.files[f"{i}/.zarray"] = v.encode(dict(**common, chunks=[64]*3, order="C", dimension_separator="/",
                    compressor=dict(id="blosc"), filters=None, dtype="|u1"))
                self.files[f"{i}/0/0/0"] = Blosc(cname="zstd", clevel=1).encode(buf)
            else:
                conf = dict(index_location="end", chunk_shape=[64]*3,
                    codecs=[dict(name="bytes"), dict(name="vc-delta3d", configuration=dict(quant=1, predictor="fast"))],
                    index_codecs=[dict(name="bytes", configuration=dict(endian="little")), dict(name="crc32c")])
                self.files[f"{i}/zarr.json"] = v.encode(dict(**common, node_type="array", data_type="uint8",
                    codecs=[dict(name="sharding_indexed", configuration=conf)],
                    chunk_grid=dict(name="regular", configuration=dict(chunk_shape=[64]*3)),
                    chunk_key_encoding=dict(name="default", configuration=dict(separator="/"))))
                frame = Delta3D().encode(buf)
                index = struct.pack("<QQ", 0, len(frame))
                self.files[f"{i}/c/0/0/0"] = frame + index + struct.pack("<I", google_crc32c.value(index))

    def get(self, key, rel, *, span=None, etag=None, limit=None, head=False):
        if key != self.key:
            raise v.Refused("Wrong path")
        self.requested.append((key, rel, span, head))
        if rel not in self.files:
            return None, {}
        raw = self.files[rel]
        meta = {"etag": self.tag}
        if span:
            a, b = span.split("-")
            lo, hi = (int(a), int(b)) if a else (len(raw)-int(b), len(raw)-1)
            meta["content-range"] = f"bytes {lo}-{hi}/{len(raw)}"
            raw = raw[lo:hi+1]
        if head:
            raw = b""
        self.nbytes += len(raw)
        return raw, meta


class Checks(unittest.TestCase):
    def test_lzw_renderer_dependency(self):
        import io
        import tifffile
        a = np.arange(256, dtype=np.uint8).reshape((16, 16))
        stream = io.BytesIO()
        tifffile.imwrite(stream, a, compression="lzw", metadata=None)
        stream.seek(0)
        np.testing.assert_array_equal(tifffile.imread(stream), a)

    def test_exact_both_layouts(self):
        for ver in (2, 3):
            for mode in ("stride", "max"):
                with self.subTest(version=ver, mode=mode):
                    f = Fixture(ver, mode)
                    e, _ = c.certify(f, f.key, "sample")
                    docs, _, before = v.verify(e, f)
                    self.assertEqual(e["rule"], mode)
                    self.assertEqual(before == docs[v.document(ver)], mode == "max")
                    for rel in set(docs)-{v.document(ver)}:
                        self.assertEqual(docs[rel], f.files[rel])
                    with tempfile.TemporaryDirectory() as td:
                        dest = Path(td)/"new"
                        v.export(e, docs, before, dest)
                        self.assertEqual((dest/"before"/v.document(ver)).read_bytes(), before)
                        with self.assertRaises(FileExistsError):
                            v.export(e, docs, before, dest)

    def test_abstain(self):
        for ver in (2, 3):
            for mode in ("empty", "shift", "mean", "mixed"):
                with self.subTest(version=ver, mode=mode):
                    f = Fixture(ver, mode)
                    with self.assertRaises(v.Refused):
                        c.certify(f, f.key, "bad")

    def test_missing_and_corrupt(self):
        f = Fixture(3, "stride")
        key = "0/c/0/0/0"
        old = f.files.pop(key)
        with self.assertRaises(v.Refused):
            c.certify(f, f.key, "missing")
        f.files[key] = old[:-1] + bytes([old[-1] ^ 1])
        with self.assertRaises(v.Refused):
            c.certify(f, f.key, "crc")
        ix = struct.pack("<QQ", len(old), 128)
        f.files[key] = old[:-20] + ix + struct.pack("<I", google_crc32c.value(ix))
        with self.assertRaises(v.Refused):
            c.certify(f, f.key, "bounds")

    def test_existing_or_changed(self):
        for ver in (2, 3):
            f = Fixture(ver, "stride")
            e, _ = c.certify(f, f.key, "example")
            changed = copy.deepcopy(e)
            changed["evidence"]["1"]["samples"][0]["errors"]["stride"] += 1
            with self.assertRaises(v.Refused):
                v.verify(changed, f)
            f.tag = '"' + "1"*32 + '"'
            with self.assertRaises(v.Refused):
                v.verify(e, f)
            root = v.document(ver)
            old = f.files[root]
            f.files[root] = old + b" "
            with self.assertRaises(v.Refused):
                v.verify(e, f)
            f.files[root] = v.corrected(old, ver, "stride")
            with self.assertRaises(v.Refused):
                c.certify(f, f.key, "already")

    def test_no_consolidated(self):
        f = Fixture(2, "stride")
        f.files[".zmetadata"] = b"{}"
        with self.assertRaises(v.Refused):
            c.certify(f, f.key, "stale")

    def test_read_only(self):
        f = Fixture(3, "stride")
        e, _ = c.certify(f, f.key, "allowed")
        docs, arrays, _ = v.verify(e, f)
        with v.serve(f.key, docs, arrays, port=0) as url:
            authority, path = url[7:].split("/", 1)
            def call(key, **kwargs):
                req = http.client.HTTPConnection(authority, timeout=2)
                req.request(kwargs.pop("method", "GET"), f"/{path}/{key}", **kwargs)
                res = req.getresponse()
                answer = res.status, res.read(), res.getheader("Location")
                req.close()
                return answer
            self.assertEqual(call("zarr.json")[:2], (200, docs["zarr.json"]))
            rel = "0/c/0/0/0"
            self.assertEqual(call(rel, headers={"Range":"bytes=-20"}), (307, b"", v.ROOT + f.key + rel))
            for bad in ("..", "1/c/0/2/0", "0/c/0/0/0?query", "0/0/0/0", "zarr.json%2f", "00/c/0/0/0"):
                self.assertEqual(call(bad)[0], 404)
            self.assertEqual(call(rel, headers={"Host":"external.invalid"})[0], 403)
            self.assertEqual(call(rel, headers={"Origin":"http://example.invalid"})[0], 403)
            self.assertNotEqual(call("zarr.json", method="PUT")[0], 200)


if __name__ == "__main__":
    unittest.main()

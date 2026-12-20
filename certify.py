"""Build a sampled origin index. Compare actual data at every adjacent pair of levels.

No truth based on filenames or model IDs. Missing objects never supply evidence.
"""
from __future__ import annotations

import argparse
import contextlib
import functools
import itertools
import json
import re
import struct
import sys
import time
from pathlib import Path

import numpy as np
from numcodecs import blosc

from surface_view import (Public, Refused, block_doc, corrected, document, encode,
                          hashes, metadata, need, sha, validate_key, version)

MAXINT = 2 ** 64 - 1
RULES = ("stride", "max")
POINTS = ((.41, .5, .5), (.61, .52, .48), (.29, .41, .54), (.73, .58, .46),
          (.49, .43, .58), (.51, .57, .41), (.32, .61, .48), (.67, .39, .53))


def byte_range(source, key, rel, first, last, total=None, etag=None):
    """first=None requests a suffix containing last bytes."""
    size = last if first is None else last - first + 1
    span = f"-{last}" if first is None else f"{first}-{last}"
    data, headers = source.get(key, rel, span=span, etag=etag, limit=size)
    if data is None:
        need(first is None, "A shard vanished while reading")
        return None, None, None
    h = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", headers["content-range"])
    need(h and len(data) == size, "Incorrect range response")
    start, stop, length = map(int, h.groups())
    need((start, stop) == ((length-size, length-1) if first is None else (first, last)), "Unexpected offset")
    need(total is None or total == length, "Changed shard size")
    return data, headers["etag"], length


def index_record(index, count, number, length):
    import google_crc32c
    need(len(index) == count * 16 + 4 and 0 <= number < count, "Bad index length")
    need(google_crc32c.value(index[:-4]) == int.from_bytes(index[-4:], "little"), "Corrupt shard index")
    off, size = struct.unpack_from("<QQ", index, 16 * number)
    if off == size == MAXINT:
        return None
    need(0 < size <= 2**23 and off + size <= length - len(index), "Out of bounds chunk")
    return off, size


class Blocks:
    def __init__(self, source, key, docs, arrays):
        self.source = source
        self.key = key
        self.docs = docs
        self.arrays = arrays
        self.v = version(key)
        self.objects = {}
        self.read = functools.lru_cache(maxsize=7)(self.read_one)
        self.index = functools.lru_cache(maxsize=6)(self.read_index)

    def pin(self, rel, etag):
        need(etag and etag == self.objects.setdefault(rel, etag), "Changing source version")

    def read_index(self, rel, count):
        raw, etag, size = byte_range(self.source, self.key, rel, None, 16*count + 4)
        if raw is not None:
            self.pin(rel, etag)
        return raw, etag, size

    def read_one(self, g, pos):
        shape, outer, inner = self.arrays[g]
        need(all(0 <= j * inner < n for j, n in zip(pos, shape)), "Block outside array")
        n = outer // inner
        path = "/".join(str(j // n) for j in pos)
        result = np.empty((inner,)*3, dtype=np.uint8)
        if self.v == 2:
            rel = f"{g}/{path}"
            data, headers = self.source.get(self.key, rel, limit=inner**3 + 1024)
            if data is None:
                return None
            self.pin(rel, headers["etag"])
            need(len(data) >= 16 and int.from_bytes(data[4:8], "little") == result.nbytes
                 and int.from_bytes(data[12:16], "little") == len(data), "Blosc size mismatch")
            blosc.decompress(data, result)
        else:
            from vc_delta3d import Delta3D
            rel = f"{g}/c/{path}"
            raw, etag, size = self.index(rel, n**3)
            if raw is None:
                return None
            j = (pos[0] % n * n + pos[1] % n)*n + pos[2] % n
            pair = index_record(raw, n**3, j, size)
            if pair is None:
                return None
            offset, num = pair
            frame, *_ = byte_range(self.source, self.key, rel, offset, offset + num - 1, size, etag)
            Delta3D().decode(frame, out=result)
        return result

    def close(self):
        self.read.cache_clear()
        self.index.cache_clear()


def errors(fine, coarse):
    """Return exact disagreement counts against every phase, max and two mean conventions."""
    shape = tuple(coarse.shape)
    need(fine.shape == tuple(2*n for n in shape), "Unpaired support")
    counts = {}
    for phase in itertools.product((0, 1), repeat=3):
        q = fine[tuple(slice(x, None, 2) for x in phase)]
        name = "stride" if not any(phase) else "phase_" + "".join(map(str, phase))
        counts[name] = int(np.count_nonzero(q != coarse))
    cells = fine.reshape(*(d for n in shape for d in (n, 2)))
    maximum = cells.max(axis=(1, 3, 5))
    counts["max"] = int(np.count_nonzero(coarse != maximum))
    totals = cells.sum(axis=(1, 3, 5), dtype=np.uint16)
    counts["mean_floor"] = int(np.count_nonzero(coarse != totals//8))
    counts["mean_rounded"] = int(np.count_nonzero(coarse != np.rint(totals/8)))
    return counts


def identify(counts):
    exact = [k for k, v in counts.items() if not v]
    if len(exact) != 1 or exact[0] not in RULES:
        return None
    margin = min(v for k, v in counts.items() if k != exact[0])
    if margin < 32:
        return None
    return exact[0], margin


def inspect_pair(blocks, g, pos):
    fshape, _, width = blocks.arrays[g-1]
    cshape, _, cw = blocks.arrays[g]
    need(width == cw, "Varying inner chunk grid")
    start = [p*width for p in pos]
    cp = tuple(x // 2 // cw for x in start)
    span = [min((n-x)//2, b-x//2, width//2) for n, b, x in zip(fshape, cshape, start)]
    if min(span) < 1:
        return None
    a = blocks.read(g-1, pos)
    if a is None:
        return None
    b = blocks.read(g, cp)
    if b is None:
        return None
    roi = tuple(slice(0, 2*s) for s in span)
    crop = tuple(slice(x//2 % cw, x//2 % cw+s) for x, s in zip(start, span))
    before = a[roi]
    after = b[crop]
    e = errors(before, after)
    return dict(block=list(pos), comparison=list(cp), examined=int(after.size), nonzero=int(np.count_nonzero(after)),
                fine_sha=sha(before.tobytes()), coarse_sha=sha(after.tobytes()), errors=e)

def infer(blocks, g, points=POINTS):
    fshape, _, width = blocks.arrays[g-1]
    used, rows, absent, cumulative = set(), [], [], {}
    for pt in points:
        pos = tuple(int(p*n) // width for p, n in zip(pt, fshape))
        if pos in used:
            continue
        used.add(pos)
        row = inspect_pair(blocks, g, pos)
        if row is None:
            absent.append(list(pos))
            continue
        rows.append(row)
        for k, v in row["errors"].items():
            cumulative[k] = cumulative.get(k, 0) + v
        need(any(cumulative[k] == 0 for k in RULES), f"Contradictory samples at level {g}")
        if sum(identify(r["errors"]) is not None for r in rows) >= 2 and identify(cumulative):
            break
    inferred = identify(cumulative)
    need(inferred is not None, f"Insufficient evidence at level {g}")
    return dict(rule=inferred[0], min_contrast=inferred[1], examined=sum(r["examined"] for r in rows),
                samples=rows, missing=absent)


def certify(source, key, name, *, points=POINTS):
    validate_key(key)
    start = time.perf_counter()
    before = source.nbytes
    docs, arrays = metadata(source, key)
    with contextlib.closing(Blocks(source, key, docs, arrays)) as blocks:
        evidence = {str(i): infer(blocks, i, points) for i in range(1, len(arrays))}
        rules = {e["rule"] for e in evidence.values()}
        need(len(rules) == 1, "Different reduction rules between levels")
        rule = rules.pop()
        v = version(key)
        new = corrected(docs[document(v)], v, rule)
        entry = dict(id=name, key=key, rule=rule, documents=hashes(docs), out_sha=sha(new),
                     evidence=evidence, objects=blocks.objects)
        stats = dict(seconds=time.perf_counter() - start, bytes=source.nbytes-before)
        return entry, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", help="Catalog key, from PHerc.../ through .zarr/")
    parser.add_argument("output", type=Path, help="New local JSON file")
    parser.add_argument("--id", default="view")
    opt = parser.parse_args()
    need(re.fullmatch(r"[a-zA-Z0-9._-]{1,64}", opt.id), "Invalid ID")
    need(not opt.output.exists(), "Use a new output file")
    blosc.set_nthreads(1)
    with contextlib.closing(Public()) as source:
        entry, stats = certify(source, opt.key, opt.id)
    with opt.output.open("xb") as f:
        f.write(encode(dict(version=1, stores=[entry])))
    print(entry["rule"], stats)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, TypeError, IndexError, OSError) as exc:
        sys.exit(f"Stopped: {exc}")

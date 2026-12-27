"""Sample-aligned spin-magnitude extraction for the O4c hierarchy events.

Streams posterior_samples[0:1536] per event from the LVK GWTC-6.0
parameter-estimation release (zenodo.24406113) by HTTP byte range, verifies
the mass_1 column bitwise against the reduced hierarchy arrays, and writes
spin/{event}.npz with a1, a2, chi_eff. Resumes at event level; safe to
re-run. Requires network access and the api record list (fetched once).

    python scripts/steps/o4c_spin_extraction.py
"""
import hashlib
import io
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import requests

DATA = Path(__file__).resolve().parents[2] / "data/gwtc6_o4c/hierarchy"
RECORD = 24406113
CACHE = DATA / "spin_api_records.json"


class Remote(io.RawIOBase):
    """Range-request reader over one Zenodo file, with retry on 429."""

    def __init__(self, row):
        self.size = row["size"]
        self.url = f"https://zenodo.org/records/{RECORD}/files/" + row["key"]
        self.pos = 0
        self.cache = {}
        self.s = requests.Session()

    def tell(self):
        return self.pos

    def seek(self, p, w=0):
        self.pos = [0, self.pos, self.size][w] + p
        return self.pos

    def readinto(self, b):
        a = self.pos
        end = a + len(b)
        for start, x in self.cache.items():
            if start <= a and end <= start + len(x):
                break
        else:
            start = max(0, a - 32768)
            last = min(self.size, max(end, start + 262144)) - 1
            time.sleep(1.8)
            r = self.s.get(self.url, headers={"Range": f"bytes={start}-{last}"}, timeout=75)
            if r.status_code == 429:
                time.sleep(max(65, int(r.headers.get("retry-after", 60))))
                return self.readinto(b)
            assert r.status_code == 206 and r.headers["Content-Range"] == f"bytes {start}-{last}/{self.size}", r.status_code
            x = self.cache[start] = r.content
        b[:] = x[a - start:end - start]
        self.pos = end
        return len(b)


def load_rows():
    if CACHE.exists():
        return json.load(open(CACHE))["files"]
    r = requests.get(f"https://zenodo.org/api/records/{RECORD}", timeout=60)
    r.raise_for_status()
    payload = r.json()
    CACHE.write_text(json.dumps(payload))
    return payload["files"]


def extract():
    rows = load_rows()
    dest = DATA / "spin"
    dest.mkdir(exist_ok=True)
    done = fail = 0
    for rep in range(3):
        for p in sorted(DATA.glob("GW*.npz")):
            o = dest / p.name
            if o.exists():
                done += 1
                continue
            try:
                a = np.load(p)
                row = next(r for r in rows if p.stem in r["key"])
                stream = Remote(row)
                if not rep:
                    block = bytearray(3_000_000)
                    stream.readinto(block)
                    stream.seek(0)
                with h5py.File(stream, "r") as f:
                    x = f[str(a["model"])]["posterior_samples"][:1536]
                    np.testing.assert_array_equal(x["mass_1"], a["mass_1"])
                    np.savez_compressed(o, a1=x["a_1"], a2=x["a_2"], chi=x["chi_eff"])
                print("OK", p.name, flush=True)
                done += 1
            except Exception as e:
                print("FAIL", p.name, str(e)[:100], flush=True)
                fail += 1
                time.sleep(4)
        if not list(sorted(DATA.glob("GW*.npz"))) or all((dest / p.name).exists() for p in DATA.glob("GW*.npz")):
            break
    print(f"extraction complete: {done} present, {fail} failures this pass")


def verify():
    man = json.load(open(DATA / "spin_manifest.json"))["files"]
    bad = []
    for stem, h in man.items():
        p = DATA / "spin" / (stem + ".npz")
        if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != h:
            bad.append(stem)
    print(f"verification: {len(man) - len(bad)}/{len(man)} spin files match manifest" + (f"; missing/mismatch: {bad}" if bad else ""))
    return not bad


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--verify":
        sys.exit(0 if verify() else 1)
    extract()

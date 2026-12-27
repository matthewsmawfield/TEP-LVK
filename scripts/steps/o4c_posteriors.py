import io
import h5py
import requests
import numpy as np
import csv
import time
from pathlib import Path

D = Path(__file__).resolve().parents[2] / "data/gwtc6_o4c"


class Remote(io.RawIOBase):
    def __init__(self, row):
        self.size = row["size"]
        self.url = "https://zenodo.org/records/24406113/files/" + row["key"]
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
            r = self.s.get(
                self.url, headers={"Range": f"bytes={start}-{last}"}, timeout=75
            )
            if r.status_code == 429:
                time.sleep(max(65, int(r.headers.get("retry-after", 60))))
                raise RuntimeError("Rate limited. Rerun to resume.")
            assert (
                r.status_code == 206
                and r.headers["Content-Range"] == f"bytes {start}-{last}/{self.size}"
            ), r.status_code
            x = self.cache[start] = r.content
        b[:] = x[a - start : end - start]
        self.pos = end
        return len(b)


out = D / "hierarchy"


def main():
    out.mkdir(exist_ok=True)
    response = requests.get("https://zenodo.org/api/records/24406113", timeout=90)
    response.raise_for_status()
    rows = response.json()["files"]
    names = [
        r["name"]
        for r in csv.DictReader((D / "o4c_inventory.csv").open())
        if r["candidate_for_holdout"] == "True" or r["name"] == "GW250207_115645"
    ]
    for n in names:
        fetch(n, rows)


def fetch(n, rows):
    dest = out / (n + ".npz")
    if dest.exists():
        return
    if not dest.exists():
        row = next(r for r in rows if n in r["key"])
        remote = Remote(row)
        with h5py.File(remote, "r") as f:
            k = next(
                (x for x in f if x == "C00:IMRPhenomXPHM-SpinTaylor:Bilby"), None
            ) or next(x for x in f if x.endswith(":Bilby"))
            v = f[k]["posterior_samples"]
            x = v[:1536]
            pri = f[k]["priors"]

            a = pri["analytic"]
            pr = str(
                a[()]
                if isinstance(a, h5py.Dataset)
                else {
                    i: a[i][()]
                    for i in ["chirp_mass", "mass_ratio", "luminosity_distance"]
                    if i in a
                }
            )
            np.savez_compressed(
                dest,
                model=k,
                prior=pr,
                **{
                    i: x[i]
                    for i in ["mass_1", "mass_2", "luminosity_distance", "redshift"]
                },
            )
            print("OK", n, flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Download and verify the public LVK GWTC-6 cosmology data-release inputs."""

from __future__ import annotations

import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.utils.logger import TEPLogger, print_status, set_step_logger

DATA_DIR = PROJECT_ROOT / "data" / "raw" / "lvk_gwtc6_cosmo"
RESULTS_DIR = PROJECT_ROOT / "results" / "outputs"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_PATH = RESULTS_DIR / "step_00e_download_gwtc6_cosmo.json"

FILES = {
    "README.md": "5105156a85a8a6b9a0866fbd0a93310e",
    "gwtc6_cosmo_runs_list.txt": "75b9a7f47029b452fa3c6f79cc4634a8",
    "results.tar.gz": "50c4996b7db4432e2c6d607dc72cc32c",
    "gwcosmo-FAR-LT-inf-SNR-gt-0-mixture-semi_o1_o2-real_o3_o4a_o4bc-polar_spins_20260902012458UTC_PEspin_prior_Eq14.h5": "0fac2d0d7ad695d3ef10a770b5384170",
}
BASE_URL = "https://zenodo.org/records/24369472/files"


def md5sum(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".download")
    with urllib.request.urlopen(url) as response, tmp.open("wb") as out:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
    tmp.replace(dest)


def main() -> dict:
    print_status("[STEP 00e] Downloading/verifying GWTC-6 cosmology data release...", "PROCESS")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    rows = {}
    for name, expected in FILES.items():
        path = DATA_DIR / name
        status = "present"
        if not path.exists() or md5sum(path) != expected:
            status = "downloaded" if not path.exists() else "replaced_checksum_mismatch"
            print_status(f"  Fetching {name} from Zenodo...", "INFO")
            download(f"{BASE_URL}/{name}", path)
        md5 = md5sum(path)
        rows[name] = {
            "status": "PASS" if md5 == expected else "CHECKSUM_MISMATCH",
            "action": status,
            "size_bytes": path.stat().st_size,
            "md5": md5,
            "expected_md5": expected,
            "url": f"{BASE_URL}/{name}",
        }
        if md5 != expected:
            raise RuntimeError(f"Checksum mismatch after download: {name}")

    result = {
        "step": "00e_download_gwtc6_cosmo",
        "status": "PASS",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "zenodo_record": "10.5281/zenodo.24369472",
        "files": rows,
    }
    OUTPUT_PATH.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print_status(f"[STEP 00e] Complete. Verified {len(rows)} files.", "SUCCESS")
    return result


if __name__ == "__main__":
    log_dir = PROJECT_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = TEPLogger("step_00e_download_gwtc6_cosmo", log_dir / "step_00e_download_gwtc6_cosmo.log")
    set_step_logger(logger)
    main()

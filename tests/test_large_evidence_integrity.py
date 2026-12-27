"""Integrity checks for compressed large-result evidence artifacts."""

import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _sha256_stream(stream):
    h = hashlib.sha256()
    for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
        h.update(chunk)
    return h.hexdigest()


def test_step02_independent_redshifts_compressed_roundtrip_hash():
    base = ROOT / "results" / "outputs"
    manifest = json.loads((base / "step_02_independent_redshifts_sha256.json").read_text())
    compressed = base / "step_02_independent_redshifts.json.gz"
    raw = base / "step_02_independent_redshifts.json"
    assert compressed.stat().st_size == manifest["compressed_size_bytes"]
    assert raw.stat().st_size == manifest["uncompressed_size_bytes"]
    with gzip.open(compressed, "rb") as stream:
        assert _sha256_stream(stream) == manifest["uncompressed_sha256"]

"""
Step 5: MODEL INTEGRITY (the first security feature).

Two locks on every saved model file:
  * SHA-256 hash -> a fingerprint. Change ONE byte and the fingerprint changes.
  * HMAC-SHA256  -> a fingerprint made with a SECRET KEY. An attacker who
                    edits the model can recompute a SHA-256, but cannot
                    recompute the HMAC without the key.

Remember: a failed check proves the file CHANGED, not that the change was evil.
"""
import hashlib
import hmac
import json
import secrets
from datetime import datetime, timezone
from pathlib import Path


def load_or_create_key(path="keys/hmac.key") -> bytes:
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(secrets.token_bytes(32))
    return path.read_bytes()


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hmac_file(path, key: bytes) -> str:
    return hmac.new(key, Path(path).read_bytes(), hashlib.sha256).hexdigest()


class ModelRegistry:
    """A tiny 'trusted list' of model files and their fingerprints."""

    def __init__(self, manifest_path="checkpoints/manifest.json", key: bytes = None):
        self.path = Path(manifest_path)
        self.key = key or load_or_create_key()
        self.entries = json.loads(self.path.read_text()) if self.path.exists() else {}

    def register(self, name, file_path, note=""):
        self.entries[name] = {
            "file": str(file_path),
            "sha256": sha256_file(file_path),
            "hmac": hmac_file(file_path, self.key),
            "registered_at": datetime.now(timezone.utc).isoformat(),
            "note": note,
        }
        self.path.write_text(json.dumps(self.entries, indent=2))

    def verify(self, name, file_path=None):
        entry = self.entries.get(name)
        if entry is None:
            return {"name": name, "status": "UNKNOWN_MODEL"}
        file_path = file_path or entry["file"]
        actual_sha = sha256_file(file_path)
        sig_ok = hmac.compare_digest(hmac_file(file_path, self.key), entry["hmac"])
        if actual_sha != entry["sha256"]:
            status = "TAMPERED (hash mismatch)"
        elif not sig_ok:
            status = "TAMPERED (signature invalid - manifest was also edited)"
        else:
            status = "OK"
        return {"name": name, "status": status,
                "expected_sha256": entry["sha256"][:16] + "...",
                "actual_sha256": actual_sha[:16] + "..."}

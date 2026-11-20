
"""Authenticate checkpoint releases and restore an approved copy atomically."""
import hashlib
import hmac
import io
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch


def atomic_write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        pending = Path(temporary.name)
        try:
            temporary.write(data)
            temporary.flush()
            os.fsync(temporary.fileno())
            temporary.close()
            pending.replace(path)
        finally:
            temporary.close()
            pending.unlink(missing_ok=True)


def seal(data, release, key):
    message = release.encode("utf-8") + b"\x00" + data
    return hmac.new(key, message, hashlib.sha256).hexdigest()


def read_approved(path, release, key, expected):
    data = Path(path).read_bytes()
    if not hmac.compare_digest(seal(data, release, key), expected):
        raise ValueError("Checkpoint authentication failed")
    return data


def recover(deployed, backup, release, key, expected):
    """Verify exactly the bytes that will be loaded, and restore on mismatch."""
    try:
        data = read_approved(deployed, release, key, expected)
        restored = False
    except (FileNotFoundError, ValueError):
        data = read_approved(backup, release, key, expected)
        # Parse before deployment so an unusable artifact never replaces the current copy.
        weights = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
        atomic_write(deployed, data)
        return weights, True
    return torch.load(io.BytesIO(data), map_location="cpu", weights_only=True), restored

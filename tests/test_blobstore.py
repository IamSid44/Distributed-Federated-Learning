import hashlib

import pytest

from dfl.blobstore.store import BlobCorrupted, BlobStore


def test_put_is_idempotent_and_content_addressed(tmp_path):
    s = BlobStore(tmp_path)
    a = s.put(b"weights")
    assert a == hashlib.sha256(b"weights").hexdigest()
    assert s.put(b"weights") == a
    assert s.keys() == [a]
    assert s.get(a) == b"weights"


def test_put_rejects_wrong_claimed_hash(tmp_path):
    s = BlobStore(tmp_path)
    with pytest.raises(BlobCorrupted):
        s.put(b"x", expected_sha=hashlib.sha256(b"y").hexdigest())
    assert s.keys() == []


def test_get_detects_corruption_on_disk(tmp_path):
    s = BlobStore(tmp_path)
    a = s.put(b"model")
    (tmp_path / a[:2] / a).write_bytes(b"tampered")
    with pytest.raises(BlobCorrupted):
        s.get(a)

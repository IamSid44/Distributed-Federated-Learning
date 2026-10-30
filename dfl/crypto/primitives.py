"""Thin wrappers over `cryptography`: X25519, HKDF, AES-GCM and a ChaCha20 PRG.

We never implement primitives ourselves, only the protocol on top of them.
"""

from __future__ import annotations

import numpy as np
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

_RAW = serialization.Encoding.Raw


def new_keypair() -> tuple[bytes, bytes]:
    """(private, public), 32 raw bytes each."""
    sk = X25519PrivateKey.generate()
    return (sk.private_bytes(_RAW, serialization.PrivateFormat.Raw, serialization.NoEncryption()),
            sk.public_key().public_bytes(_RAW, serialization.PublicFormat.Raw))


def public_of(private: bytes) -> bytes:
    return X25519PrivateKey.from_private_bytes(private).public_key().public_bytes(
        _RAW, serialization.PublicFormat.Raw)


def agree(private: bytes, peer_public: bytes, info: bytes) -> bytes:
    """32-byte key from X25519 + HKDF-SHA256. Symmetric: agree(a, B) == agree(b, A)."""
    peer = X25519PublicKey.from_public_bytes(peer_public)
    shared = X25519PrivateKey.from_private_bytes(private).exchange(peer)
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=info).derive(shared)


def seal(key: bytes, plaintext: bytes, aad: bytes) -> bytes:
    import os

    nonce = os.urandom(12)
    return nonce + AESGCM(key).encrypt(nonce, plaintext, aad)


def open_sealed(key: bytes, blob: bytes, aad: bytes) -> bytes:
    """Raises cryptography.exceptions.InvalidTag on tampering or a wrong key/aad."""
    return AESGCM(key).decrypt(blob[:12], blob[12:], aad)


def prg_uint32(seed: bytes, n: int) -> np.ndarray:
    """n pseudorandom uint32 values: the ChaCha20 keystream under a 32-byte seed.
    Deterministic in the seed, so both ends of a pairwise mask expand the same vector."""
    if len(seed) != 32:
        raise ValueError("PRG seed must be 32 bytes")
    enc = Cipher(algorithms.ChaCha20(seed, b"\x00" * 16), mode=None).encryptor()
    stream = enc.update(b"\x00" * (4 * n))
    return np.frombuffer(stream, dtype="<u4").copy()

"""Compatibility shim: the address-rewriting table lives in dfl.net.routes."""

from dfl.net.routes import resolve as route

__all__ = ["route"]

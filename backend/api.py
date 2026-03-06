"""
API module entrypoint.

This wrapper allows importing `app` from `api.py` while keeping `app.py` runnable.
"""

from app import app

__all__ = ["app"]

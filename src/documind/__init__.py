"""DocuMind: modular document ingestion, parsing, and intelligence platform."""

from __future__ import annotations

from importlib import metadata
from typing import Final

__app_name__: Final[str] = "documind"
__version__: Final[str] = "0.1.0"
__all__ = ["__app_name__", "__version__", "get_package_info", "get_version"]


def get_version() -> str:
    """Return the installed package version, falling back to source metadata."""
    try:
        return metadata.version(__app_name__)
    except metadata.PackageNotFoundError:
        return __version__


def get_package_info() -> dict[str, str]:
    """Return basic identifying metadata for the DocuMind runtime."""
    return {
        "name": __app_name__,
        "version": get_version(),
        "description": "Modular document ingestion, parsing, and intelligence platform.",
    }

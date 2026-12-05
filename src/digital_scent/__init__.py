"""Digital Scent Reproduction System package."""

from digital_scent.config import configure_local_runtime_dirs

configure_local_runtime_dirs()

__all__ = ["__version__", "configure_local_runtime_dirs"]
__version__ = "1.0.0"

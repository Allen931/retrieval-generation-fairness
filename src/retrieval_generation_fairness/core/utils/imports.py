from __future__ import annotations


def require_dependency(import_name: str, package_name: str | None = None) -> None:
    """Raise a consistent error when an optional dependency is unavailable."""
    try:
        __import__(import_name)
    except ModuleNotFoundError as exc:
        package = package_name or import_name
        raise RuntimeError(
            f"Optional dependency '{package}' is required for this component. "
            f"Install it with: python -m pip install {package}"
        ) from exc

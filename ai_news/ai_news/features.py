"""Feature-router registry — the seam that keeps post-MVP features additive.

Each feature (the MVP 'core', and later the archive/charts, the review loop,
trends, ...) registers an ``APIRouter`` and an optional
async startup hook here. ``server.main`` imports the feature modules for their
registration side effects, then calls ``install_features(app)``. Adding a
feature is: write a module that calls ``register_feature(...)`` and import it —
no edits to the app wiring.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from fastapi import APIRouter, FastAPI

logger = logging.getLogger(__name__)

StartupHook = Callable[[FastAPI], Awaitable[None]]
ShutdownHook = Callable[[FastAPI], Awaitable[None]]


@dataclass
class Feature:
    name: str
    router: APIRouter | None = None
    on_startup: StartupHook | None = None
    # Runs at app shutdown, before the DB engine is disposed — for a feature
    # that owns a background task or a long-lived resource (the MCP server).
    on_shutdown: ShutdownHook | None = None


_FEATURES: dict[str, Feature] = {}


def register_feature(
    name: str,
    router: APIRouter | None = None,
    *,
    on_startup: StartupHook | None = None,
    on_shutdown: ShutdownHook | None = None,
) -> Feature:
    """Register a feature. Idempotent by name (re-registration overwrites)."""
    feature = Feature(name=name, router=router, on_startup=on_startup, on_shutdown=on_shutdown)
    _FEATURES[name] = feature
    logger.debug("Registered feature %r", name)
    return feature


def iter_features() -> list[Feature]:
    return list(_FEATURES.values())


def feature_names() -> list[str]:
    return sorted(_FEATURES)


def install_features(app: FastAPI) -> None:
    """Mount every registered feature's router onto the app."""
    for feature in _FEATURES.values():
        if feature.router is not None:
            app.include_router(feature.router)
            logger.info("Mounted feature router: %s", feature.name)


async def run_startup_hooks(app: FastAPI) -> None:
    for feature in _FEATURES.values():
        if feature.on_startup is not None:
            await feature.on_startup(app)


async def run_shutdown_hooks(app: FastAPI) -> None:
    """Reverse registration order; one hook's failure never skips the rest."""
    for feature in reversed(list(_FEATURES.values())):
        if feature.on_shutdown is not None:
            try:
                await feature.on_shutdown(app)
            except Exception:
                logger.exception("Shutdown hook for feature %r failed", feature.name)

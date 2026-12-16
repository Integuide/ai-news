"""Tests for the feature-router registry seam."""

from fastapi import APIRouter, FastAPI
from fastapi.testclient import TestClient

from ai_news import features


def test_register_and_install():
    # Snapshot + isolate the global registry for this test.
    saved = dict(features._FEATURES)
    try:
        features._FEATURES.clear()
        r = APIRouter()

        @r.get("/_probe")
        async def probe():
            return {"ok": True}

        async def hook(app):
            app.state._probe_ran = True

        features.register_feature("probe", r, on_startup=hook)
        assert "probe" in features.feature_names()

        app = FastAPI()
        features.install_features(app)
        # Asked over HTTP: since FastAPI 0.16x an included router is one entry in
        # app.routes, not its routes copied in, so a path scan finds nothing.
        assert TestClient(app).get("/_probe").json() == {"ok": True}
    finally:
        features._FEATURES.clear()
        features._FEATURES.update(saved)


async def test_run_startup_hooks():
    saved = dict(features._FEATURES)
    try:
        features._FEATURES.clear()
        ran = {}

        async def hook(app):
            ran["yes"] = True

        features.register_feature("h", None, on_startup=hook)
        app = FastAPI()
        await features.run_startup_hooks(app)
        assert ran.get("yes") is True
    finally:
        features._FEATURES.clear()
        features._FEATURES.update(saved)


def test_core_feature_registered_on_import():
    import server.routes  # noqa: F401

    assert "core" in features.feature_names()

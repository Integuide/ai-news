"""The ChatGPT plugin package (``integrations/chatgpt-plugin``) against the
rules OpenAI's plugin portal applies on upload and before review.

The limits are OpenAI's, from "Upload and submit your plugin" and "Package
your plugin" (developers.openai.com/plugins, read 2026-12-21). A package that
breaks one is refused at upload or sent back at review, and nothing else in the
suite reads these files, so a stale field would otherwise go unnoticed until an
upload.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

from ai_news import digest
from server import mcp_tools

_PKG = Path(__file__).resolve().parents[1] / "integrations" / "chatgpt-plugin"
_SCHEMA = "https://agent-plugins.org/schemas/1.0.0/plugin.schema.json"
# OpenAI's whole list, from `plugin_category_unknown` in "Plugin submission
# errors" (developers.openai.com/plugins/deploy/submission-errors, read
# 2026-12-22). 1.0.1 said "News", which blocks submission.
_CATEGORIES = {
    "Productivity", "Creativity", "Developer Tools", "Business & Operations",
    "Data & Analytics", "Communication", "Education & Research", "Security",
    "Finance", "Healthcare", "Travel", "Entertainment", "Other",
}


def _plugin() -> dict:
    return json.loads((_PKG / "plugin.json").read_text(encoding="utf-8"))


def _openai() -> dict:
    return _plugin()["extensions"]["com.openai"]


def test_package_identity():
    p = _plugin()
    assert p["$schema"] == _SCHEMA
    assert len(p["name"]) <= 64 and p["name"].islower() and "--" not in p["name"]
    major, minor, patch = p["version"].split(".")
    assert all(part.isdigit() for part in (major, minor, patch))
    assert len(p["keywords"]) <= 25


def test_listing_fields_fit_the_portal_limits():
    ui = _openai()["interface"]
    assert 0 < len(ui["displayName"]) <= 30
    assert 0 < len(ui["shortDescription"]) <= 30
    assert 0 < len(ui["longDescription"]) <= 4000
    assert 0 < len(ui["developerName"]) <= 80
    assert ui["category"] in _CATEGORIES
    assert len(ui["capabilities"]) <= 20
    assert all(len(c) <= 120 for c in ui["capabilities"])
    prompts = ui["defaultPrompt"]
    assert len(prompts) <= 3 and len(set(prompts)) == len(prompts)
    assert all(len(x) <= 128 and "@" not in x for x in prompts)
    for key in ("websiteURL", "supportURL", "privacyPolicyURL", "termsOfServiceURL"):
        assert ui[key].startswith("https://") and len(ui[key]) <= 1024
    assert len(ui["brandColor"]) == 7 and ui["brandColor"].startswith("#")


def test_the_listing_says_the_sites_ai_line():
    # The site, the email, the MCP instructions and /connect say AI_CAVEAT; the
    # listing says it too, so a later change to the line fails here until the
    # listing follows (and the package version is bumped for the new upload).
    line = digest.AI_CAVEAT.rstrip(".")
    assert line in _openai()["interface"]["longDescription"]
    assert "AI-generated" not in json.dumps(_plugin())


def test_the_listing_claims_only_what_the_tools_do():
    # No tool sends a notification or says how an edition was checked, so the
    # listing mentions neither. These are the wordings to keep out, not every
    # way to make either claim.
    ui = _openai()["interface"]
    text = " ".join([_plugin()["description"], ui["shortDescription"], ui["longDescription"],
                     *ui["capabilities"], _openai()["publication"]["release_notes"]]).lower()
    assert "what's happening in ai" in text
    for claim in ("notif", "be told", "for review", "reviewed", "edition.published"):
        assert claim not in text, claim


def _png_size(path: Path) -> tuple[int, int]:
    head = path.read_bytes()[:24]
    assert head[:8] == b"\x89PNG\r\n\x1a\n", path
    return struct.unpack(">II", head[16:24])


def test_icons_are_packaged_square_pngs():
    ui = _openai()["interface"]
    for key in ("logo", "composerIcon"):
        rel = ui[key]
        assert rel.startswith("./assets/")
        path = _PKG / rel[2:]
        assert path.stat().st_size <= 5 * 1024 * 1024
        w, h = _png_size(path)
        assert w == h and 48 <= w <= 4096


def test_review_cases_are_complete_and_name_real_tools():
    review = _openai()["review"]
    cases = review["test_cases"]
    assert len(cases["positive"]) == 5 and len(cases["negative"]) == 3
    for case in cases["positive"]:
        assert case["description"] and case["prompt"] and case["expected_behavior"]
        named = [t.strip() for t in case["tools_triggered"].split(",")]
        assert named and all(t in mcp_tools.TOOLS for t in named), named
    for case in cases["negative"]:
        assert case["description"] and case["prompt"]
    # Reviewer credentials never ride in the package (the portal rejects them).
    assert "test_credentials" not in review and "reviewer_instructions" not in review


def test_mcp_json_declares_one_public_server_with_no_auth():
    # "For a new public submission, set extensions["com.openai"].auth.type on
    # the remote server entry in mcp.json"; without it the upload fails with
    # mcp_auth_incomplete. "none": /mcp needs no sign-in (docs/mcp.md).
    cfg = json.loads((_PKG / "mcp.json").read_text(encoding="utf-8"))
    assert cfg["$schema"] == "https://agent-plugins.org/schemas/1.0.0/mcp.schema.json"
    (server,) = cfg["mcpServers"].values()
    assert server["type"] == "streamable-http"
    assert server["url"] == "https://news.integuide.com/mcp"
    assert server["extensions"]["com.openai"]["auth"] == {"type": "none"}
    assert "headers" not in server


def test_the_package_holds_only_what_the_portal_accepts():
    # No hooks, no .app.json, no skills: the directory refuses hooks and app
    # references, and this plugin is its MCP server alone.
    names = {p.relative_to(_PKG).as_posix() for p in _PKG.rglob("*") if p.is_file()}
    assert names == {"plugin.json", "mcp.json", "assets/logo.png", "assets/logo.svg"}

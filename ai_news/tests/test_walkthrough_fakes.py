"""Every fake a walkthrough installs replaces something that exists.

The walkthroughs run the real pipeline offline by assigning stand-ins onto
module attributes (``itemops._fetch_page_html = _sim...``). Assigning to a
name the module no longer has raises nothing: the fake is simply never
called and the real code runs, network included. That is how
walkthrough_email_system kept faking ``itemops.get_with_retry`` after #1180
moved the page fetch to ``_fetch_page_html`` (found 2026-12-05). This reads
each script's ``<imported name>.<attr> = ...`` assignments and checks that
every target attribute exists.
"""

import ast
import importlib
from pathlib import Path

import pytest

SCRIPTS = sorted((Path(__file__).resolve().parents[1] / "scripts").glob("walkthrough_*.py"))


def _imported_names(tree: ast.AST) -> dict[str, str]:
    names: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                names[a.asname or a.name.split(".")[0]] = a.name if a.asname else a.name.split(".")[0]
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            for a in node.names:
                names[a.asname or a.name] = f"{node.module}.{a.name}"
    return names


def _resolve(dotted: str):
    try:
        return importlib.import_module(dotted)
    except ImportError:
        parent, _, attr = dotted.rpartition(".")
        return getattr(importlib.import_module(parent), attr)


def test_there_are_walkthroughs_to_check():
    assert len(SCRIPTS) >= 5


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.name)
def test_every_patched_attribute_exists(script):
    tree = ast.parse(script.read_text())
    names = _imported_names(tree)
    missing = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if (isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name)
                    and target.value.id in names):
                owner = _resolve(names[target.value.id])
                if not hasattr(owner, target.attr):
                    missing.append(f"line {node.lineno}: {target.value.id}.{target.attr}")
    assert not missing, f"{script.name} patches names that don't exist: {missing}"

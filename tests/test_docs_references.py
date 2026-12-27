"""Docs may be reworded freely; what they link to, run, and install must exist."""

from __future__ import annotations

import argparse
import re
import shlex
from pathlib import Path

import pytest

import bo_forge
from bo_forge.cli import build_parser
from bo_forge_api.cli import build_parser as build_api_parser
from bo_forge_app.cli import build_parser as build_app_parser

ROOT = Path(__file__).resolve().parents[1]
DOCS = sorted([*ROOT.glob("*.md"), *(ROOT / "docs").rglob("*.md")])
# These record earlier releases, whose commands and pins are not expected to stay current.
HISTORY = {"CHANGELOG.md", "ROADMAP_V0_TO_V1.md", "ROADMAP_V1_X.md", "ROADMAP_V2_X.md"}
CURRENT_DOCS = [path for path in DOCS if path.name not in HISTORY]
# The app tutorial names files that the reader creates while following it.
TUTORIAL_OUTPUT = "09_app_created_"
FENCE = re.compile(r"^```(\w*)\n(.*?)^```", re.M | re.S)


def _doc_id(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def _anchors(path: Path) -> set[str]:
    prose = FENCE.sub("", path.read_text(encoding="utf-8"))
    headings = re.findall(r"^#+ (.+)$", prose, re.M)
    # GitHub drops a leading emoji but keeps the space after it, as a leading hyphen.
    return {re.sub(r"[^\w\- ]", "", heading.lower()).rstrip().replace(" ", "-")
            for heading in headings}


def _parser_options() -> dict[str, set[str]]:
    core = build_parser()
    commands = next(action for action in core._actions
                    if isinstance(action, argparse._SubParsersAction)).choices
    parsers = {"bo-forge": core, "bo-forge-app": build_app_parser(),
               "bo-forge-api": build_api_parser(),
               **{f"bo-forge {name}": parser for name, parser in commands.items()}}
    return {name: set(parser._option_string_actions) for name, parser in parsers.items()}


def _documented_commands(path: Path) -> list[tuple[str, list[str]]]:
    commands = []
    for language, block in FENCE.findall(path.read_text(encoding="utf-8")):
        if language not in {"bash", "sh", "shell", "zsh"}:
            continue
        for line in block.replace("\\\n", " ").splitlines():
            line = re.sub(r"\bpython -m bo_forge_app\b", "bo-forge-app", line)
            line = re.sub(r"\bpython -m bo_forge\b", "bo-forge", line)
            match = re.match(r"\s*(?:\S*/)?(bo-forge(?:-app|-api)?)(?:\s+(.*))?$", line)
            if match:
                commands.append((match[1], shlex.split(match[2] or "", comments=True)))
    return commands


@pytest.mark.parametrize("path", DOCS, ids=_doc_id)
def test_local_links_resolve(path: Path) -> None:
    prose = FENCE.sub("", path.read_text(encoding="utf-8"))
    broken = []
    for target in re.findall(r"\]\(([^)\s]+)\)", prose):
        if re.match(r"[a-z]+:", target):
            continue
        filename, _, anchor = target.partition("#")
        linked = (path.parent / filename) if filename else path
        if not linked.exists() or (
            anchor and linked.suffix == ".md" and anchor not in _anchors(linked)
        ):
            broken.append(target)
    assert broken == []


@pytest.mark.parametrize("path", CURRENT_DOCS, ids=_doc_id)
def test_documented_commands_exist(path: Path) -> None:
    options = _parser_options()
    unknown = []
    for program, arguments in _documented_commands(path):
        name = program
        if program == "bo-forge" and arguments and not arguments[0].startswith("-"):
            name = f"{program} {arguments[0]}"
        flags = {item.partition("=")[0] for item in arguments if item.startswith("--")}
        if name not in options or flags - options[name]:
            unknown.append(" ".join([program, *arguments]))
    assert unknown == []


def test_command_check_reads_the_documented_commands() -> None:
    documented = [command for path in CURRENT_DOCS for command in _documented_commands(path)]
    assert len(documented) > 50


@pytest.mark.parametrize("path", CURRENT_DOCS, ids=_doc_id)
def test_install_pins_and_example_files_are_current(path: Path) -> None:
    content = path.read_text(encoding="utf-8")
    pins = set(re.findall(r"github\.com/angzeli/bo-forge@v([\d.]+\d)", content))
    assert pins <= {bo_forge.__version__}
    files = set(re.findall(
        r"(?:configs/\d\d_\w+\.yaml|notebooks/\d\d_\w+\.ipynb|"
        r"examples/\d\d_\w+_campaign_log\.csv)", content,
    ))
    assert sorted(name for name in files
                  if TUTORIAL_OUTPUT not in name and not (ROOT / name).is_file()) == []

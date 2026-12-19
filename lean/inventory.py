"""Audit production definitions, Lake inputs and behavioral source selectors."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import tomllib

LEAN = Path(__file__).resolve().parent
PROJECT = LEAN.parent
SEMANTICS = PROJECT.parent / "language-semantics"
RUST = (
    SEMANTICS / "rust-lean/.lake/build/lib/lean/rust-tools/debug/rust-fragment-extract"
)
PYTHON = SEMANTICS / "pyo3-lean/PyO3/effects.py"
SELECTOR = re.compile(
    r'(?:rust\w+FromFile|python(?:Typed|State)FromFile)%\s+"([^"]+)"\s+"([^"]+)"'
)


CONTROL_FILE = re.compile(r'pythonControlFile%\s+"([^"]+)"')
CONTROL = re.compile(r'pythonControlFromFile%\s+"([^"]+)"\s+"([^"]+)"')
PROGRAM = re.compile(r'def (py\w+) : List Body := pythonControlFile% "([^"]+)"')
CHECKED = re.compile(
    r"^def (claims\w+) : List Contract := \[\n(.*?)^\]\n+"
    r"theorem \w+ : Verified \1 (py\w+) :=\s+verify_sound \(by decide\)",
    re.MULTILINE | re.DOTALL,
)
CLAIM = re.compile(r'^  (?:result|effect|fails) "([^"]+)"', re.MULTILINE)


@dataclass(frozen=True)
class Body:
    """One lexical function or method body before macro expansion."""

    file: Path
    name: str
    exposed: bool
    proofs: tuple[str, ...]
    control: tuple[str, ...]
    outcome: str | None


def sources() -> list[Path]:
    """Fail if any production file is missing from either build or scan."""
    paths = set((PROJECT / "src").rglob("*.rs"))
    paths.update((PROJECT / "python/pintrs").rglob("*.py"))
    config = tomllib.loads((LEAN / "lakefile.toml").read_text())
    need = next(lib["needs"] for lib in config["lean_lib"] if lib["name"] == "Pintrs")
    inputs = {
        (LEAN / item["path"]).resolve()
        for item in config["input_file"]
        if item["name"] in need
    }
    script = LEAN / "Pintrs/Effects.lean"
    scan = {
        (script.parent / name).resolve()
        for name in re.findall(r'effectsFromFile%\s+"([^"]+)"', script.read_text())
    }
    if paths != inputs or paths != scan:
        raise ValueError(f"source mismatch {paths ^ inputs}, scan {paths ^ scan}")
    return sorted(paths)


def proof_modules() -> list[Path]:
    """Only allow selections in the import closure checked by Check.lean."""
    paths = {p.stem: p for p in (LEAN / "Pintrs").glob("*.lean")}
    pending = [LEAN / "Pintrs.lean"]
    imported: set[str] = set()
    while pending:
        source = pending.pop().read_text()
        for name in re.findall(r"^import Pintrs\.(\w+)$", source, re.MULTILINE):
            if name not in imported:
                imported.add(name)
                pending.append(paths[name])
    if paths.keys() != imported:
        raise ValueError(f"unimported proof modules {paths.keys() - imported}")
    return sorted(paths.values())


def outcomes(modules: list[Path]) -> dict[tuple[Path, str], str]:
    """Resolve the file named in each checked contract theorem."""
    selector = LEAN / "Pintrs/PythonControl.lean"
    programs = {
        key: (selector.parent / path).resolve()
        for key, path in PROGRAM.findall(selector.read_text())
    }
    checked: dict[tuple[Path, str], str] = {}
    for module in modules:
        if not module.stem.startswith("Outcomes"):
            continue
        text = module.read_text()
        matched = 0
        for group in CHECKED.finditer(text):
            source = programs[group[3]]
            for entry in CLAIM.finditer(group[2]):
                key = source, entry[1]
                if key in checked:
                    raise ValueError(f"duplicate outcome contract {key}")
                matched += 1
                line = text.count("\n", 0, group.start(2) + entry.start()) + 1
                checked[key] = f"[{module.stem}](Pintrs/{module.name}#L{line})"
        if matched != len(CLAIM.findall(text)):
            raise ValueError(f"outcome contracts outside checked sets in {module}")
    return checked


def inventory() -> list[Body]:
    """Match selectors to the same trees the two shared extractors inspect."""
    references: dict[tuple[Path, str], list[str]] = defaultdict(list)
    flow: dict[tuple[Path, str], list[str]] = defaultdict(list)
    programs: dict[Path, str] = {}
    modules = proof_modules()
    checked = outcomes(modules)
    for module in modules:
        text = module.read_text()
        for relative in CONTROL_FILE.findall(text):
            source = (module.parent / relative).resolve()
            if source in programs:
                raise ValueError(f"duplicate control input {source}")
            programs[source] = module.stem
        for path, name in CONTROL.findall(text):
            flow[(module.parent / path).resolve(), name].append(module.stem)
        for path, selector in SELECTOR.findall(text):
            name = re.sub("<[^>]+>", "", selector.split("@")[0])
            references[(module.parent / path).resolve(), name].append(module.stem)
    bodies: list[Body] = []
    remaining = set(references) | set(flow) | set(checked)
    files = sources()
    python = {p for p in files if p.suffix == ".py"}
    if programs.keys() != python:
        raise ValueError(f"control inputs differ {programs.keys() ^ python}")
    for path in files:
        command = (
            [str(RUST), str(path), "", "--effects"]
            if path.suffix == ".rs"
            else [sys.executable, "-I", "-B", str(PYTHON), str(path)]
        )
        result = subprocess.run(command, check=True, capture_output=True)  # noqa: S603
        for row in json.loads(result.stdout):
            key = path, row["name"]
            proofs = tuple(dict.fromkeys(references[key]))
            control = (programs[path], *flow[key]) if path in programs else ()
            remaining.discard(key)
            bodies.append(
                Body(
                    path.relative_to(PROJECT),
                    key[1],
                    row["exposed"],
                    proofs,
                    control,
                    checked.get(key),
                )
            )
    missing = [(b.file, b.name) for b in bodies if not b.proofs and not b.outcome]
    if missing:
        raise ValueError(f"missing typed extraction or outcome contract {missing}")
    if remaining:
        raise ValueError(f"unmatched source selectors {remaining}")
    return bodies


def main() -> None:
    """List every definition and the modules that lower its body."""
    bodies = inventory()
    print("# Source inventory\n")
    print("All direct field writes are tracked by [Effects](Pintrs/Effects.lean).")
    print("Every Python body has a model of control flow and expression evaluation.")
    print("[PythonCalls](Pintrs/PythonCalls.lean) checks positional arguments against")
    print("Rust declarations. Outcome contracts restrict returned values and effects")
    print("of finite Python executions under the [documented assumptions](README.md).")
    print("The counts measure source selection. A body can have both kinds of proof.\n")
    print("| Source | Bodies | Typed extraction | Outcome contract | Neither |")
    print("|---|---:|---:|---:|---:|")
    groups = {
        "Rust": [b for b in bodies if b.file.suffix == ".rs"],
        "PyO3 methods (included in Rust)": [b for b in bodies if b.exposed],
        "Python": [b for b in bodies if b.file.suffix == ".py"],
    }
    for key, group in groups.items():
        n = sum(bool(body.proofs) for body in group)
        contracts = sum(bool(body.outcome) for body in group)
        neither = sum(not body.proofs and not body.outcome for body in group)
        print(f"| {key} | {len(group)} | {n} | {contracts} | {neither} |")
    for path in sorted({b.file for b in bodies}):
        print(f"\n## [{path}](../{path})\n")
        print("| Definition | Typed extraction | Outcome contract | Control flow |")
        print("|---|---|---|---|")
        for body in (b for b in bodies if b.file == path):
            refs = ", ".join(f"[{m}](Pintrs/{m}.lean)" for m in body.proofs)
            flow = ", ".join(f"[{m}](Pintrs/{m}.lean)" for m in body.control)
            print(f"| `{body.name}` | {refs} | {body.outcome or ''} | {flow} |")


if __name__ == "__main__":
    main()

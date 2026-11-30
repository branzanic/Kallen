#!/usr/bin/env python3
"""Generate kallen/nao/ -- the OpenMolcas projection of HERMES -- from the HERMES source.

Kallen needs four things from HERMES: the NAO construction, the Molden reader, the
per-atom coefficient organiser and the Molcas reader. In HERMES these live inside
modules that also carry Turbomole, ORCA and Gaussian I/O. This script extracts only
what Kallen uses: for each seed name it takes the top-level definition from the HERMES
module, follows every module-level name that definition references, and writes the
closure out in the original source order, unedited. Imports between HERMES modules are
re-pointed to the matching generated module.

    python3 tools/vendor_from_hermes.py --hermes /path/to/HERMES        # regenerate
    python3 tools/vendor_from_hermes.py --hermes /path/to/HERMES --check  # exit 1 on drift

The generated files must not be edited. Fix HERMES and regenerate, so that there is one
implementation of the basis and a second copy cannot drift (the way a duplicated m_l
ordering table once let the Gaussian and Turbomole d-ordering bugs survive for months).
"""
import argparse
import ast
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "kallen" / "nao"
ORGANON = Path("ergasterion") / "organon"

# generated module -> (HERMES source file, seed names)
SPEC = {
    "construction": ("compute_nao_from_turbomole.py",
                     ["AOBasisFunction", "compute_nao_from_density",
                      "transform_mos_to_nao_basis", "derive_nao_tiers"]),
    "molden": ("compute_nao_from_orca.py",
               ["BOHR_TO_ANG", "_parse_gto_lines", "parse_molden_mos"]),
    "coefficients": ("hermes_grs_from_checkpoint.py", ["organize_coefficients"]),
    "molcas": ("compute_nao_from_molcas.py", None),  # None: every top-level def but main()
}
# HERMES module name -> generated module, for re-pointing cross imports
REMAP = {"compute_nao_from_turbomole": "construction",
         "compute_nao_from_orca": "molden",
         "compute_nao_from_molcas": "molcas",
         "hermes_grs_from_checkpoint": "coefficients"}
DEFS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Assign, ast.AnnAssign)


def defined_names(node):
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return {node.name}
    if isinstance(node, ast.Assign):
        return {n.id for t in node.targets for n in ast.walk(t) if isinstance(n, ast.Name)}
    if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
        return {node.target.id}
    return set()


def used_names(node):
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def extract(src_text, seeds, available):
    """Closure of `seeds` over module-level definitions; returns generated source."""
    tree = ast.parse(src_text)
    body = tree.body
    by_name = {}
    for i, node in enumerate(body):
        if isinstance(node, DEFS):
            for n in defined_names(node):
                by_name.setdefault(n, []).append(i)
    if seeds is None:
        seeds = [n.name for n in body
                 if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name != "main"]
    keep, todo = set(), list(seeds)
    for s in seeds:
        if s not in by_name:
            raise SystemExit(f"seed {s!r} is not defined at module level")
    while todo:
        name = todo.pop()
        for i in by_name.get(name, []):
            if i in keep:
                continue
            keep.add(i)
            todo.extend(n for n in used_names(body[i]) if n in by_name)
    needed = set().union(*(used_names(body[i]) for i in keep))
    # Module-level imports bound to a name the kept code uses.
    imports = []
    for node in body:
        if isinstance(node, ast.Import):
            al = [a for a in node.names if (a.asname or a.name.split(".")[0]) in needed]
            if al:
                imports.append("import " + ", ".join(
                    a.name + (f" as {a.asname}" if a.asname else "") for a in al))
        elif isinstance(node, ast.ImportFrom):
            al = [a for a in node.names if (a.asname or a.name) in needed]
            if not al:
                continue
            mod = node.module or ""
            if node.level == 0 and mod == "__future__":
                imports.insert(0, "from __future__ import " + ", ".join(a.name for a in al))
                continue
            if mod in REMAP:
                target = REMAP[mod]
                missing = [a.name for a in al if a.name not in available.get(target, set())]
                if missing:
                    raise SystemExit(f"{mod}: {missing} are imported but not vendored "
                                     f"into {target}.py -- add them to SPEC")
                mod = "." + target
            names = ", ".join(a.name + (f" as {a.asname}" if a.asname else "") for a in al)
            imports.append(f"from {mod} import {names}")
    seg = [ast.get_source_segment(src_text, body[i], padded=False) for i in sorted(keep)]
    # Re-attach decorators, which get_source_segment leaves out.
    out = []
    for i, s in zip(sorted(keep), seg):
        node = body[i]
        decos = getattr(node, "decorator_list", [])
        lines = src_text.splitlines()
        if decos:
            first = min(d.lineno for d in decos)
            s = "\n".join(lines[first - 1:node.lineno - 1]) + "\n" + s
        out.append(s)
    provided = set().union(*(defined_names(body[i]) for i in keep))
    return imports, out, provided


def hermes_commit(hermes):
    try:
        c = subprocess.run(["git", "-C", str(hermes), "rev-parse", "--short", "HEAD"],
                           capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(hermes), "status", "--porcelain", "--",
                                str(ORGANON)], capture_output=True, text=True).stdout.strip()
        return c + (" + uncommitted changes in ergasterion/organon" if dirty else "")
    except Exception:
        return "unknown"


def build(hermes):
    files, available = {}, {}
    order = ["construction", "molden", "coefficients", "molcas"]
    for mod in order:
        src_file, seeds = SPEC[mod]
        text = (hermes / ORGANON / src_file).read_text()
        imports, segs, provided = extract(text, seeds, available)
        available[mod] = provided
        header = (f'"""GENERATED by tools/vendor_from_hermes.py -- do not edit.\n\n'
                  f"Extracted from HERMES {ORGANON / src_file}: the definitions Kallen uses\n"
                  f"and everything they reference, in source order, unedited. Regenerate\n"
                  f'instead of editing; see kallen/nao/PROVENANCE.md.\n"""\n')
        files[mod + ".py"] = header + "\n".join(imports) + "\n\n\n" + "\n\n\n".join(segs) + "\n"
    files["__init__.py"] = ('"""The OpenMolcas projection of HERMES (generated; see PROVENANCE.md)."""\n')
    return files


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--hermes", required=True, help="HERMES repository root")
    ap.add_argument("--check", action="store_true", help="exit 1 if kallen/nao/ is out of date")
    a = ap.parse_args()
    hermes = Path(a.hermes).resolve()
    files = build(hermes)
    if a.check:
        stale = [n for n, t in files.items() if not (OUT / n).exists() or (OUT / n).read_text() != t]
        print("kallen/nao is up to date with HERMES" if not stale
              else f"kallen/nao is OUT OF DATE: {', '.join(stale)}")
        sys.exit(1 if stale else 0)
    OUT.mkdir(parents=True, exist_ok=True)
    for n, t in files.items():
        (OUT / n).write_text(t)
    (OUT / "SOURCE").write_text(f"HERMES {hermes_commit(hermes)}\n")
    for n, t in files.items():
        print(f"  wrote kallen/nao/{n}  ({t.count(chr(10))} lines)")


if __name__ == "__main__":
    main()

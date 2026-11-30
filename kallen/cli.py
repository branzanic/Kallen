"""Command line: `kallen hf ...` and `kallen dyson ...`.

    python3 -m kallen hf    --molden PROJ.scf.molden [--window all] [--pairs 1,2]
    python3 -m kallen dyson --reference PROJ.rasscf.molden --dyson PROJ.dys.molden.SF.1 \\
                            --output PROJ.log --ea-ev -1.15 [--pairs 1,2] [--hf-reference PROJ.scf.molden]

The pre-0.2 form without a subcommand (kallen.py --reference ... --dyson ... --output ...)
is still accepted and runs the Dyson route.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from . import __version__
from .spectral import (HARTREE_EV, completeness, grs_terms, midgap, nearest_pole,
                       orbital_label, parse_window)


def parse_pairs(spec: str) -> List[Tuple[int, int]]:
    out = []
    for chunk in spec.split():
        for part in chunk.split(";"):
            if part.strip():
                a, b = part.split(",")
                out.append((int(a), int(b)))
    return out


def _organize(C_nao, nao_occ, ao_list, tiers):
    from .nao.coefficients import organize_coefficients
    return organize_coefficients(C_nao, nao_occ, ao_list, nao_tiers=tiers, selection="tier")


# ── Hartree-Fock ──────────────────────────────────────────────────────────────

def run_hf(args) -> int:
    from .scf import read_scf
    print(f"Kallen {__version__} — G_rs from Hartree-Fock orbitals (unit weights)")
    print("=" * 62)
    res = read_scf(args.molden)
    print(f"  SCF Molden     : {args.molden}")
    print(f"  atoms / AOs    : {len(res['elements'])} / {len(res['ao_list'])}")
    print(f"  NAO basis      : built from the SCF density")
    for label, C_nao, eps, occ in res["spins"]:
        coeffs = _organize(C_nao, res["nao_occupancies"], res["ao_list"], res["tiers"])
        ef, homo, lumo = midgap(eps, occ)
        if args.ef is not None:
            ef = args.ef
        window = parse_window(args.window, homo, lumo, len(eps))
        pairs = (parse_pairs(args.pairs) if args.pairs
                 else [(a, b) for a in sorted(coeffs) for b in sorted(coeffs) if a < b])
        print(f"\n  spin           : {label}")
        print(f"  orbitals       : {len(eps)}, HOMO = {homo + 1}, LUMO = {lumo + 1} (1-based)")
        print(f"  window         : MOs {window[0] + 1}-{window[-1] + 1} ({len(window)} orbitals)")
        print(f"  E_F            : {ef:.6f} Ha ({'set' if args.ef is not None else 'midgap'})")
        print(f"  nearest orbital: {nearest_pole(ef, [eps[k] for k in window]):.3f} eV away")
        print(f"\n{'pair':>10} {'G_rs (1/Ha)':>14} {'largest term':>14} {'from orbital':>14}")
        print("-" * 56)
        for a, b in pairs:
            try:
                ts = grs_terms(coeffs, a, b, ef, eps, window)
            except KeyError as exc:
                print(f"{a:4d}-{b:<5d}   skipped: {exc}")
                continue
            g = sum(t.contribution for t in ts)
            top = max(ts, key=lambda t: abs(t.contribution))
            print(f"{a:4d}-{b:<5d} {g:>14.6f} {top.contribution:>14.6f} "
                  f"{orbital_label(top.n, homo, lumo):>14}")
            if args.terms:
                print(f"{'':>6}{'MO':>10} {'eps (eV)':>10} {'C_r C_s':>12} {'1/(E_F-e)':>12} {'term':>12}")
                for t in ts:
                    print(f"{'':>6}{orbital_label(t.n, homo, lumo):>10} {t.energy_ev:>10.3f} "
                          f"{t.weight:>12.6f} {1.0 / t.denom_ha:>12.4f} {t.contribution:>12.6f}")
    return 0


# ── Dyson ─────────────────────────────────────────────────────────────────────

def run_dyson(args, ap) -> int:
    from .nao.construction import derive_nao_tiers
    from .nao.molcas import compute_nao_from_molcas, resolve_fermi_energy
    for f in (args.reference, args.dyson, args.output):
        if not Path(f).exists():
            ap.error(f"not found: {f}")

    print(f"Kallen {__version__} — G_rs from Dyson orbitals")
    print("=" * 62)
    try:
        res = compute_nao_from_molcas(args.reference, args.dyson, args.output,
                                      pole_source=args.poles)
    except ValueError as exc:
        hint = "" if "--poles best" in str(exc) else \
            ". For decks with MS- or XMS-CASPT2, use --poles best"
        ap.error(f"{exc}{hint}")
    D_nao = res["C_nao"]
    poles = np.asarray(res["energies"], float)
    gam = np.asarray(res["pole_strengths"], float)
    # E_F is not a property of the ionisation spectrum. Placing it needs the electron
    # affinity as well, i.e. an anion calculation: the midgap of the cation poles alone
    # is the least-bound pole itself, where the denominator vanishes. So it is resolved
    # explicitly and never defaulted.
    # IP_1 is the least-bound pole: poles are stored as -IP, so it is the largest of them.
    ip_ha = float(-np.max(poles))
    e_neutral = res["state_energies"][args.poles][0]
    try:
        ef, ea_ha, ef_source = resolve_fermi_energy(
            ip_ha, poles, e_neutral, args.poles, args.output, ef=args.ef,
            anion_output=args.anion_output, anion_energy=args.anion_energy,
            ea_ev=args.ea_ev, verbose=False)
    except ValueError as exc:
        ap.error(str(exc))
    if ef_source.startswith("PLACEHOLDER"):
        ap.error("cannot place E_F: it needs an electron affinity. Supply one of "
                 "--anion-output, --anion-energy, --ea-ev, or set --ef directly. "
                 "The only parameter-free fallback is the least-bound pole, where "
                 "G_rs diverges.")
    try:
        tiers = derive_nao_tiers(res["ao_list"], res["nao_occupancies"])
    except Exception:
        tiers = None
    coeffs = _organize(D_nao, res["nao_occupancies"], res["ao_list"], tiers)

    print(f"\n  poles retained : {len(poles)}  ({args.poles})")
    print(f"  E_F            : {ef:.6f} Ha   ({ef_source})")
    print(f"  nearest pole   : {nearest_pole(ef, poles):.3f} eV away")
    print(f"  SUM gamma_n    : {completeness(gam):.4f}")
    print(f"  atoms with NAOs: {len(coeffs)}")
    pairs = (parse_pairs(args.pairs) if args.pairs
             else [(a, b) for a in sorted(coeffs) for b in sorted(coeffs) if a < b])

    # Optional orbital comparison from the SCF step of the SAME run, in the NAO basis of
    # the CASSCF reference, so that only the weights differ between the two sums.
    hf = None
    if args.hf_reference:
        from .scf import read_scf
        h = read_scf(args.hf_reference, basis=res)
        label, C_nao, eps, occ = h["spins"][0]
        hcoeffs = _organize(C_nao, res["nao_occupancies"], res["ao_list"], tiers)
        _, homo, lumo = midgap(eps, occ)
        window = parse_window(args.hf_window, homo, lumo, len(eps))
        hf = (hcoeffs, eps, window)
        print(f"  orbital ref    : {args.hf_reference}")
        print(f"                   {homo + 1} occupied of {len(eps)} orbitals, "
              f"window MOs {window[0] + 1}-{window[-1] + 1}, at the Dyson E_F")

    print(f"\n{'pair':>10} {'G_rs (1/Ha)':>14} {'largest term':>14} {'from IP (eV)':>13}")
    print("-" * 56)
    for a, b in pairs:
        ts = grs_terms(coeffs, a, b, ef, poles)
        g = sum(t.contribution for t in ts)
        top = max(ts, key=lambda t: abs(t.contribution)) if ts else None
        print(f"{a:4d}-{b:<5d} {g:>14.6f} "
              f"{(top.contribution if top else float('nan')):>14.6f} "
              f"{(top.ip_ev if top else float('nan')):>13.3f}")
        if hf is not None:
            hc, heps, hwin = hf
            g_orb = sum(t.contribution for t in grs_terms(hc, a, b, ef, heps, hwin))
            print(f"{'':>6}orbital (gamma=1, {len(hwin)} orbitals): {g_orb:>12.6f}")
        if args.terms:
            print(f"{'':>6}{'n':>4} {'IP (eV)':>10} {'gamma':>9} "
                  f"{'d_r d_s':>12} {'1/(E_F-E)':>12} {'term':>12}")
            for t in ts:
                gm = gam[t.n] if t.n < len(gam) else float("nan")
                print(f"{'':>6}{t.n:>4} {t.ip_ev:>10.3f} {gm:>9.4f} "
                      f"{t.weight:>12.6f} {1.0 / t.denom_ha:>12.4f} "
                      f"{t.contribution:>12.6f}")
    return 0


# ── argument parsing ──────────────────────────────────────────────────────────

def _dyson_args(p):
    p.add_argument("--reference", required=True,
                   help="$Project.rasscf.molden of the N-electron state")
    p.add_argument("--dyson", required=True,
                   help="Dyson Molden export ($Project.dys.molden.SF.<J>)")
    p.add_argument("--output", required=True,
                   help="OpenMolcas output, for the poles at full precision")
    p.add_argument("--poles", default="caspt2", choices=["caspt2", "mscaspt2", "rasscf", "best"],
                   help="which state energies to difference (default: caspt2, "
                        "state-specific). Use best for any deck with MS- or XMS-CASPT2")
    p.add_argument("--anion-output", default=None,
                   help="OpenMolcas output for the anion, giving the electron affinity")
    p.add_argument("--anion-energy", type=float, default=None,
                   help="anion total energy in Hartree, if not parsing an output")
    p.add_argument("--ea-ev", type=float, default=None,
                   help="electron affinity in eV, if known independently")
    p.add_argument("--hf-reference", default=None,
                   help="SCF Molden of the same run: adds the unit-weight orbital G_rs "
                        "in the same NAO basis, for comparison")
    p.add_argument("--hf-window", default="all",
                   help="orbital window for --hf-reference (default: all)")


def _common(p):
    p.add_argument("--pairs", default=None,
                   help="atom pairs 'r,s' separated by ; or space (default: every pair)")
    p.add_argument("--ef", type=float, default=None, help="Fermi energy in Hartree, set directly")
    p.add_argument("--terms", action="store_true", help="print every term, not just the sum")


def main(argv: Optional[List[str]] = None) -> int:
    import sys
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] not in ("hf", "dyson", "-h", "--help", "--version"):
        argv = ["dyson"] + argv          # pre-0.2 form: Dyson flags without a subcommand
    ap = argparse.ArgumentParser(prog="kallen",
                                 description="G_rs between atoms from OpenMolcas: Hartree-Fock "
                                             "orbitals or CASSCF/CASPT2 Dyson orbitals.")
    ap.add_argument("--version", action="version", version=f"kallen {__version__}")
    sub = ap.add_subparsers(dest="mode", required=True)
    p_hf = sub.add_parser("hf", help="unit-weight orbital G_rs from an SCF Molden")
    p_hf.add_argument("--molden", required=True, help="$Project.scf.molden (RHF or UHF)")
    p_hf.add_argument("--window", default="all",
                      help="orbital window: all, start:end, or HOMO-n:LUMO+m (default: all)")
    _common(p_hf)
    p_dy = sub.add_parser("dyson", help="pole-strength-weighted G_rs from RASSI Dyson orbitals")
    _dyson_args(p_dy)
    _common(p_dy)
    args = ap.parse_args(argv)
    return run_hf(args) if args.mode == "hf" else run_dyson(args, p_dy)

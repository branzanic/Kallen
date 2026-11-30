"""The spectral sum between two atoms, with Dyson weights or with unit weights.

    G_rs(E_F) = SUM_n  w_rs^n / (E_F - E_n)

Dyson form:   w_rs^n = SUM_t d_{r,t}^n d_{s,t}^n,  E_n = -IP_n   (weights carry gamma_n)
Orbital form: w_rs^k = SUM_t C_{r,t,k} C_{s,t,k},  E_k = eps_k   (every weight is unit-normed)

The numerator is contracted PER NAO TYPE and then summed, matching a type against the
same type on the other atom. This is the atom-pair contraction of the spectral
representation, meaningful only because the NAO basis is orthonormal. It is not the
double sum SUM_t SUM_u, which admits cross terms such as s(r) x p_z(s) that are not
symmetry-covariant: on pyrazine they made the four equivalent N-C pairs of a D2h molecule
come out as -0.110, +0.374, +0.569 and +0.775 instead of a single value. The single sum
s.s + p.p + d.d is invariant under rotation, and it is what HERMES forms.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

HARTREE_EV = 27.211386245988


@dataclass
class Term:
    """One pole's contribution to G_rs, kept so the sum can be read."""
    n: int
    pole_ha: float
    weight: float          # w_rs^n, signed
    denom_ha: float        # E_F - E_n
    contribution: float    # weight / denom

    @property
    def ip_ev(self) -> float:
        return -self.pole_ha * HARTREE_EV

    @property
    def energy_ev(self) -> float:
        return self.pole_ha * HARTREE_EV


def pair_weights(coeffs: Dict[int, Dict[str, np.ndarray]], atom_r: int, atom_s: int) -> np.ndarray:
    """w^n = SUM_t c_{r,t}^n c_{s,t}^n for every column n (pole or orbital)."""
    if atom_r not in coeffs or atom_s not in coeffs:
        raise KeyError(f"atom {atom_r} or {atom_s} carries no valence NAOs")
    shared = [t for t in coeffs[atom_r] if t in coeffs[atom_s]]
    if not shared:
        raise KeyError(f"atoms {atom_r},{atom_s} share no NAO type")
    return np.sum([np.asarray(coeffs[atom_r][t], float) * np.asarray(coeffs[atom_s][t], float)
                   for t in shared], axis=0)


def grs_terms(coeffs: Dict[int, Dict[str, np.ndarray]], atom_r: int, atom_s: int,
              ef_ha: float, poles_ha: Sequence[float],
              indices: Sequence[int] = None) -> List[Term]:
    """Every pole's (or orbital's) contribution to G_rs, in index order.

    `indices` restricts the sum to a window of columns; by default every column with
    a pole is used.
    """
    w = pair_weights(coeffs, atom_r, atom_s)
    n_pole = min(len(w), len(poles_ha))
    idx = range(n_pole) if indices is None else [i for i in indices if i < n_pole]
    out: List[Term] = []
    for n in idx:
        e = float(poles_ha[n])
        d = ef_ha - e
        out.append(Term(n=n, pole_ha=e, weight=float(w[n]), denom_ha=d,
                        contribution=(float(w[n]) / d if d != 0.0 else float("inf"))))
    return out


def grs(coeffs, atom_r: int, atom_s: int, ef_ha: float, poles_ha: Sequence[float],
        indices: Sequence[int] = None) -> float:
    """The sum. Diverges if E_F sits on a pole; check nearest_pole() first."""
    return float(sum(t.contribution for t in grs_terms(coeffs, atom_r, atom_s, ef_ha,
                                                       poles_ha, indices)))


def midgap(eps_ha: Sequence[float], occupations: Sequence[float]) -> Tuple[float, int, int]:
    """E_F = (eps_HOMO + eps_LUMO)/2 for an orbital spectrum. Returns (E_F, HOMO, LUMO)."""
    occ = np.asarray(occupations, float)
    occupied = np.nonzero(occ > 1e-8)[0]
    if len(occupied) == 0 or occupied[-1] + 1 >= len(occ):
        raise ValueError("no HOMO/LUMO pair: every orbital is occupied or none is")
    homo, lumo = int(occupied[-1]), int(occupied[-1] + 1)
    return 0.5 * (float(eps_ha[homo]) + float(eps_ha[lumo])), homo, lumo


def parse_window(spec: str, homo: int, lumo: int, n: int) -> List[int]:
    """'all', 'start:end' with integers or HOMO/LUMO tokens ('HOMO-10:LUMO+10').

    Integers are 1-based MO numbers, as Kallen prints them ('MOs 16-27'); the
    returned indices are 0-based, as are homo and lumo.
    """
    s = spec.strip()
    if s.lower() == "all":
        return list(range(n))

    def tok(t: str) -> int:
        t = t.strip().upper()
        for name, base in (("HOMO", homo), ("LUMO", lumo)):
            if t.startswith(name):
                rest = t[len(name):]
                return base + (int(rest) if rest else 0)
        return int(t) - 1          # 1-based MO number -> 0-based index

    a, b = s.split(":")
    lo, hi = max(0, tok(a)), min(n - 1, tok(b))
    if lo > hi:
        raise ValueError(f"empty window {spec!r}")
    return list(range(lo, hi + 1))


def orbital_label(k: int, homo: int, lumo: int) -> str:
    if k <= homo:
        return "HOMO" if k == homo else f"HOMO-{homo - k}"
    return "LUMO" if k == lumo else f"LUMO+{k - lumo}"


def nearest_pole(ef_ha: float, poles_ha: Sequence[float]) -> float:
    """min |E_F - E_n| in eV. Report it beside every coupling: a G_rs computed a
    millielectronvolt from a pole describes the prescription that placed E_F, not the
    molecule."""
    return float(np.min(np.abs(np.asarray(poles_ha, float) - ef_ha))) * HARTREE_EV


def completeness(pole_strengths: Sequence[float]) -> float:
    """SUM_n gamma_n over the retained poles: how much of the exact spectral function a
    truncated cation-state list recovers. A diagnostic of the RASSI state list."""
    return float(np.sum(np.asarray(pole_strengths, float)))

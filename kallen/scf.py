"""Hartree-Fock orbitals from an OpenMolcas SCF run, expressed in an NAO basis.

The orbital form of the spectral sum uses every canonical orbital with unit weight and
its orbital energy as the pole. Its NAO basis is built from the SCF density itself, or,
for a comparison with a Dyson calculation on the same geometry, taken from that
calculation's CASSCF reference so that only the weights differ between the two sums.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from .nao.construction import compute_nao_from_density, derive_nao_tiers, transform_mos_to_nao_basis
from .nao.molcas import parse_molcas_atoms, parse_molden_occupations, read_molden_sections
from .nao.molden import _parse_gto_lines, parse_molden_mos


def read_scf(molden: str, basis: Optional[Dict] = None) -> Dict:
    """Read $Project.scf.molden (RHF or UHF) and express the orbitals in an NAO basis.

    basis: a dict with 'nao_coeffs_ao', 'S', 'ao_list', 'nao_occupancies' (for example
    the result of the Dyson reader). If None, the NAO basis is built from this SCF
    density, which is the standalone Hartree-Fock route.

    Returns {'ao_list', 'S', 'nao_coeffs_ao', 'nao_occupancies', 'tiers',
             'spins': [(label, C_nao, eps, occ), ...], 'elements', 'coords_ang'}.
    """
    sec = read_molden_sections(molden)
    elements, coords = parse_molcas_atoms(sec)
    ao_list = _parse_gto_lines(sec.get("gto", [])[1:], elements)
    mo = parse_molden_mos({"mo": sec.get("mo", [])[1:]}, len(ao_list))
    occ_all = parse_molden_occupations(molden)
    Ca = mo["C_ao_alpha"]
    na = Ca.shape[1]
    spins = [("alpha" if mo["is_unrestricted"] else "restricted", Ca,
              np.asarray(mo["energies_alpha"], float), np.asarray(occ_all[:na], float))]
    if mo["is_unrestricted"]:
        Cb = mo["C_ao_beta"]
        spins.append(("beta", Cb, np.asarray(mo["energies_beta"], float),
                      np.asarray(occ_all[na:na + Cb.shape[1]], float)))

    if basis is None:
        if Ca.shape[0] != na:
            raise ValueError(f"SCF Molden is not square ({Ca.shape[0]} AOs, {na} MOs); "
                             "the overlap is recovered as S = inv(C C^T) and needs them all")
        S = np.linalg.inv(Ca @ Ca.T)
        P = sum((C * o) @ C.T for _, C, _, o in spins)
        n_elec = float(np.trace(S @ P))
        if abs(n_elec - sum(float(o.sum()) for *_, o in spins)) > 1e-6:
            raise ValueError("tr(SP) disagrees with the Molden occupations")
        nao_coeffs_ao, nao_occ = compute_nao_from_density(P, S, ao_list)
    else:
        if len(basis["ao_list"]) != len(ao_list):
            raise ValueError("SCF and reference Moldens have different AO bases")
        S, nao_coeffs_ao, nao_occ = basis["S"], basis["nao_coeffs_ao"], basis["nao_occupancies"]
    tiers = derive_nao_tiers(ao_list, nao_occ)
    out_spins = [(lab, transform_mos_to_nao_basis(C, nao_coeffs_ao, S), eps, occ)
                 for lab, C, eps, occ in spins]
    return {"ao_list": ao_list, "S": S, "nao_coeffs_ao": nao_coeffs_ao,
            "nao_occupancies": nao_occ, "tiers": tiers, "spins": out_spins,
            "elements": elements, "coords_ang": coords}

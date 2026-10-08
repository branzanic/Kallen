"""Dipole and Mulliken-charge matrices for the minimal-basis localisation panel (O3 + benzene)
of 03_matrix_lab.html.  Everything is precomputed in the canonical occupied MO basis,
so the in-page optimiser only ever does 12x12 similarity transforms.
Boys  = maximise  sum_i |<r>_i|^2   (equivalent to minimising the total spread, since
        sum_i <r^2>_i is invariant under an occupied-occupied rotation)
PM    = maximise  sum_i sum_A (Q^A_i)^2  with symmetrised Mulliken charges
"""
import numpy as np
from pyscf import gto, scf

mol = gto.M(atom="O 0 0 0; O 0 1.0885 0.6738; O 0 -1.0885 0.6738",
            basis="sto-3g", verbose=0)
mf = scf.RHF(mol); mf.kernel()
nocc = mol.nelectron // 2
C = mf.mo_coeff[:, :nocc]
S = mol.intor("int1e_ovlp"); R = mol.intor("int1e_r", comp=3)
ao_atom = np.array([l[0] for l in mol.ao_labels(fmt=False)])

Rmo = np.array([C.T @ R[a] @ C for a in range(3)])
SC = S @ C
Qmo = np.array([0.5 * (C[ao_atom == A].T @ SC[ao_atom == A] +
                       SC[ao_atom == A].T @ C[ao_atom == A])
                for A in range(mol.natm)])

def J(M, p=10):
    return "[[" + "],[".join(",".join(f"{x:.{p}g}" for x in r) for r in M) + "]]"
print(f'  const O3LOC={{ n:{nocc}, atoms:["O1","O2","O3"],')
print(f'    Rmo:[{",".join(J(Rmo[a]) for a in range(3))}],')
print(f'    Qmo:[{",".join(J(Qmo[A]) for A in range(3))}] }};')

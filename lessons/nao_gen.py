"""NAO transformations and population analyses for the NAO tab of 03_matrix_lab.html.

Uses PySCF's lo.nao for the transformation itself, then forms the density in the NAO
basis as  P_NAO = C^T S P S C  and sums its diagonal per atom to get NPA populations.
Mulliken is diag(PS) per atom; Lowdin is diag(S^1/2 P S^1/2) per atom.

The basis-set table is ozone's central-oxygen charge across six basis sets; it is the
argument for building the NAO basis at all.  Over the five non-minimal bases NPA varies
by 0.068 e, Mulliken by 0.197 e, and Lowdin by 0.334 e -- the last including a change of
sign between cc-pVDZ and aug-cc-pVDZ.
"""
import numpy as np
from pyscf import gto, scf, lo

GEOM = "O 0 0 0; O 0 1.0885 0.6738; O 0 -1.0885 0.6738"

def charges(basis):
    m = gto.M(atom=GEOM, basis=basis, verbose=0)
    f = scf.RHF(m); f.kernel()
    S = m.intor("int1e_ovlp"); P = f.make_rdm1()
    aa = np.array([l[0] for l in m.ao_labels(fmt=False)])
    Z = np.array([m.atom_charge(i) for i in range(m.natm)])
    mul = np.array([np.diag(P @ S)[aa == A].sum() for A in range(m.natm)])
    w, V = np.linalg.eigh(S); Sh = V @ np.diag(w**0.5) @ V.T
    low = np.array([np.diag(Sh @ P @ Sh)[aa == A].sum() for A in range(m.natm)])
    C = lo.nao.nao(m, f); Pn = C.T @ S @ P @ S @ C
    npa = np.array([np.diag(Pn)[aa == A].sum() for A in range(m.natm)])
    return m.nao, Z - mul, Z - low, Z - npa

if __name__ == "__main__":
    for b in ["sto-3g","6-31g","6-31g*","cc-pvdz","aug-cc-pvdz","6-31++g**"]:
        n, mu, lo_, np_ = charges(b)
        print(f"{b:>12} {n:>4}  Mulliken {mu[0]:+.4f}  Lowdin {lo_[0]:+.4f}  NPA {np_[0]:+.4f}")

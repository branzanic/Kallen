"""Minimal-basis (STO-3G) S, F, P for the lab. Closed shell -> RHF; O2 -> UHF triplet."""
import json, numpy as np
from pyscf import gto, scf

GEOM = {
 "h2":      ("H 0 0 0; H 0 0 0.741",                      0, 1),
 "o2":      ("O 0 0 0; O 0 0 1.208",                      0, 3),
 "o3":      ("O 0 0 0; O 0 1.0885 0.6738; O 0 -1.0885 0.6738", 0, 1),
 "benzene": (None,                                        0, 1),
}
def benzene():
    import math
    rC, rH = 1.390, 1.390+1.090
    at=[]
    for k in range(6):
        a=math.radians(60*k)
        at.append(f"C {rC*math.cos(a):.6f} {rC*math.sin(a):.6f} 0.0")
        at.append(f"H {rH*math.cos(a):.6f} {rH*math.sin(a):.6f} 0.0")
    return "; ".join(at)
GEOM["benzene"]=(benzene(),0,1)

out={}
for name,(atom,chg,spin_mult) in GEOM.items():
    mol=gto.M(atom=atom, basis="sto-3g", charge=chg, spin=spin_mult-1, verbose=0)
    S=mol.intor("int1e_ovlp")
    if mol.spin==0:
        mf=scf.RHF(mol); mf.kernel()
        P=mf.make_rdm1(); F=mf.get_fock()
        rec=dict(open_shell=False, F=[F.tolist()], P=[P.tolist()],
                 eps=[mf.mo_energy.tolist()], C=[mf.mo_coeff.tolist()],
                 occ=[mf.mo_occ.tolist()])
    else:
        mf=scf.UHF(mol); mf.kernel()
        P=np.array(mf.make_rdm1()); F=np.array(mf.get_fock())
        rec=dict(open_shell=True, F=[F[0].tolist(),F[1].tolist()],
                 P=[P[0].tolist(),P[1].tolist()],
                 eps=[mf.mo_energy[0].tolist(),mf.mo_energy[1].tolist()],
                 C=[mf.mo_coeff[0].tolist(),mf.mo_coeff[1].tolist()],
                 occ=[mf.mo_occ[0].tolist(),mf.mo_occ[1].tolist()])
    labels=[f"{mol.atom_symbol(mol.bas_atom(mol.ao_labels(fmt=False)[i][0]))}" for i in range(mol.nao)] \
           if False else [f"{l[1]}{l[0]+1} {l[2]}{l[3]}" for l in mol.ao_labels(fmt=False)]
    rec.update(S=S.tolist(), nao=int(mol.nao), labels=labels,
               energy=float(mf.e_tot), nelec=[int(mol.nelec[0]),int(mol.nelec[1])],
               coords=(mol.atom_coords()*0.52917721092).tolist(),
               atoms=[mol.atom_symbol(i) for i in range(mol.natm)],
               ao_atom=[int(l[0]) for l in mol.ao_labels(fmt=False)])
    out[name]=rec
    # sanity: tr(SP) must equal the electron count
    tr=sum(np.trace(S@np.array(p)) for p in rec["P"])
    print(f"{name:8s} nao={mol.nao:3d}  E={mf.e_tot:14.8f} Ha  "
          f"tr(SP)={tr:7.4f} (N={sum(mol.nelec)})  "
          f"{'UHF triplet' if mol.spin else 'RHF'}")
json.dump(out, open("minbasis.json","w"))
print("\nwrote minbasis.json")

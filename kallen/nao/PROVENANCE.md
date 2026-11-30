# kallen/nao — the OpenMolcas projection of HERMES

The files in this folder are **generated** by `tools/vendor_from_hermes.py` from the
HERMES source and must not be edited here. Fix HERMES and regenerate:

```bash
python3 tools/vendor_from_hermes.py --hermes /path/to/HERMES          # regenerate
python3 tools/vendor_from_hermes.py --hermes /path/to/HERMES --check  # exit 1 on drift
HERMES_ROOT=/path/to/HERMES bash tests/test_vendor.sh                 # same, as a test
```

`SOURCE` records the HERMES commit the current files were generated from.

## What is extracted, and from where

The generator takes each listed definition from the HERMES module, follows every
module-level name it references, and writes that closure out in source order, unedited.
Imports between HERMES modules are re-pointed to the matching file here. Nothing that
reads Turbomole, ORCA or Gaussian output is carried.

| file | HERMES source | what Kallen uses |
|---|---|---|
| `construction.py` | `ergasterion/organon/compute_nao_from_turbomole.py` | `AOBasisFunction`, `compute_nao_from_density` (the NAO construction), `transform_mos_to_nao_basis`, `derive_nao_tiers`, and the minimal-basis tables they read |
| `molden.py` | `ergasterion/organon/compute_nao_from_orca.py` | `_parse_gto_lines`, `parse_molden_mos`, `BOHR_TO_ANG`: the standard Molden reader with `[5D]/[7F]/[9G]` ordering, which OpenMolcas writes |
| `coefficients.py` | `ergasterion/organon/hermes_grs_from_checkpoint.py` | `organize_coefficients`: valence NAOs by tier, grouped by atom and angular type |
| `molcas.py` | `ergasterion/organon/compute_nao_from_molcas.py` | the OpenMolcas reader: Molden sections, occupation-weighted CASSCF density, Dyson orbitals and pole strengths, CASPT2 poles, E_F from IP and EA, and the rotation of JobIph Dyson orbitals into multistate CASPT2 roots (`parse_multistate_vectors`, `rotate_into_multistate`) |

The HERMES file names are historical: the NAO construction was first written in the
Turbomole reader and the Molden parser in the ORCA reader. Taking the pieces from where
they live, rather than keeping a second copy, is deliberate. A duplicated m_l ordering
table is how the Gaussian and Turbomole d-ordering bugs survived for months.

## Conventions inherited from HERMES

- NAO phase: `pnao_overlap` by default (each final NAO signed by its overlap with the
  symmetry-averaged pre-orthogonal NAO, so the p and d sets of an atom transform together).
  `HERMES_NAO_PHASE=most_diffuse` restores the older rule.
- Valence NAOs are selected by the core/valence/Rydberg tier of the construction, not by
  an occupancy cut.

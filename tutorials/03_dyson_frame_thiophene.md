# Tutorial 03 — The Dyson frame: thiophene

**Goal:** run the Dyson frame on a production calculation, find the ionisations where the
one-electron picture breaks down, compare with the Hartree–Fock frame in one command, and
reproduce Table 1 of the paper.

**Time:** ten minutes. **Needs:** numpy. All inputs are in `runs/thiophene/`.

Thiophene (C₄H₄S, a five-membered ring with one sulfur) is the textbook case of a breakdown in
the photoelectron spectrum: one of its π ionisations splits into a main band and satellites.
Atom 1 is S, atoms 2–5 are the ring carbons.

---

## 1. The deck

`runs/thiophene/thiophene_dyson.input` is commented throughout. Its parts:

| step | module | setting | why |
|---|---|---|---|
| geometry | `&GATEWAY` | `basis = cc-pVDZ`, `group = c1` | C1 keeps a fixed atomic-orbital order, which Kallen needs |
| orbitals | `&SCF` | closed-shell RHF | fixes the orbital order the active space is cut from, and writes `thiophene_dyson.scf.molden` for the Hartree–Fock frame |
| neutral | `&RASSCF` | CAS(10,10), `Inactive = 17`, 1 root | its natural orbitals define the atomic basis |
| | `>>COPY` | `$Project.rasscf.molden` → `$CurrDir/thiophene_neutral.rasscf.molden` | keep the neutral's Molden before the cation run overwrites the name (`$CurrDir`: a relative path would land in the work directory) |
| | `&CASPT2` | `Multistate = 1 1` | the neutral's CASPT2 energy |
| | `>>COPY` | `$Project.JobMix` → `JOB001` | the neutral must be the first job RASSI reads |
| cation | `&RASSCF` | CAS(9,10), 10 doublet roots | one root per ionisation |
| | `&CASPT2` | `XMultistate = 10 1 2 … 10` | the cation states mix strongly, and XMS-CASPT2 handles that mixing consistently |
| | `>>COPY` | `$Project.JobMix` → `JOB002` | the XMS-CASPT2 states, in the order of their energies |
| Dyson | `&RASSI` | `EJOB`, `DYSOn`, `DYSExport` | computes and writes the Dyson orbitals of the XMS-CASPT2 states, with their energies |

RASSI reads the JobMix files, not the JobIph files of `&RASSCF`. With JobIph it would give the
Dyson orbitals of the CASSCF states, which XMS-CASPT2 mixes and reorders: here the sulfur lone
pair and the π₁ band swap places. Kallen handles such a run too, by rotating the orbitals with
the XMS-CASPT2 eigenvectors in the output, and gets the same numbers.

The run gives the four files Kallen reads:

- `thiophene_neutral.rasscf.molden`, the neutral reference
- `thiophene_dyson.dys.molden.SF.1`, the Dyson orbitals
- `thiophene_dyson.log`, the OpenMolcas output with the state energies
- `thiophene_dyson.scf.molden`, written by `&SCF` in the same run, for the Hartree–Fock frame

If you rerun the deck, the folder also gets `thiophene_dyson.rasscf.molden`. That one is the
cation's, written by the second `&RASSCF`. Do not pass it as the reference: Kallen would report
43 electrons instead of 44.

## 2. Run both frames at once

```bash
python3 kallen.py dyson \
    --reference    runs/thiophene/thiophene_neutral.rasscf.molden \
    --dyson        runs/thiophene/thiophene_dyson.dys.molden.SF.1 \
    --output       runs/thiophene/thiophene_dyson.log \
    --poles best   --ea-ev -1.15 \
    --hf-reference runs/thiophene/thiophene_dyson.scf.molden \
    --pairs "1,2 2,3 3,4" --terms
```

- `--poles best` takes the XMS-CASPT2 energies for the cation states. It is required for this
  deck: XMS-CASPT2 prints no state-specific energies, so the default `--poles caspt2` stops with
  an error.
- `--ea-ev -1.15` is the electron affinity used for Table 1. It is negative because
  thiophene's anion is unbound. You can pass an anion calculation instead (`--anion-output`).
- `--hf-reference` adds the Hartree–Fock value for each pair, computed in the **same** atomic
  basis and at the **same** E<sub>F</sub>, so the two columns are directly comparable.

## 3. Find the breakdown

```
   Dyson binding energies match BEST (0.0011 eV) better than RASSCF (0.9618 eV): reading them as EJOB-corrected.
   orbital -> state   Molden BE      BEST pole
      1    ->   2        8.553 eV       8.553 eV
      2    ->   3        8.836 eV       8.836 eV
      3    ->   4       11.625 eV      11.624 eV
      4    ->   5       12.055 eV      12.055 eV
      ...
  poles retained : 10  (best)
  E_F            : -0.136030 Ha   (computed: -(IP+EA)/2, EA from --ea-ev)
  nearest pole   : 4.852 eV away
  SUM gamma_n    : 4.3861
```

The first line says Kallen recognised a JobMix run: the energies in the Molden file already
match the XMS-CASPT2 energies, so each orbital pairs with its own state. The pole strengths are
printed in step 6, and again in the `gamma` column of every `--terms` table:

| IP (eV) | 8.55 | 8.84 | 11.62 | **12.05** | 12.91 | 13.81 | 14.13 | 15.11 | 15.38 | 15.77 |
|---|---|---|---|---|---|---|---|---|---|---|
| γ<sub>n</sub> | 0.862 | 0.892 | 0.901 | **0.622** | 0.886 | 0.024 | 0.090 | 0.003 | 0.103 | 0.004 |

Read this as a spectrum. The main bands keep 86–90% one-electron character. The one at
12.05 eV keeps only 62%: that is the π₁ breakdown. The small values (0.090 and 0.103, and the
smaller ones) are the satellites, where the lost intensity reappears. Hartree–Fock would draw
each main band at height 1 and no satellites at all.

## 4. Compare the frames

```
      pair    G_rs (1/Ha)   largest term  from IP (eV)
--------------------------------------------------------
   1-2          -0.673492      -0.639331        11.624
      orbital (gamma=1, 94 orbitals):    -0.189338
   2-3           1.378466       1.084137         8.553
      orbital (gamma=1, 94 orbitals):     2.348745
   3-4           0.718337       0.939352         8.836
      orbital (gamma=1, 94 orbitals):     0.448911
```

The first line of each pair is the Dyson frame. The `orbital` line is the Hartree–Fock frame:
all 94 orbitals at weight 1.

| pair | Hartree–Fock | Dyson | ratio |
|---|---|---|---|
| S1–C2 | −0.189 | −0.673 | 3.6 |
| C2–C3 | +2.349 | +1.378 | 0.59 |
| C3–C4 | +0.449 | +0.718 | 1.6 |

The frames differ by up to a factor of 3.6, and in both directions. Keep in mind what each sum
covers. The Hartree–Fock frame includes all 94 orbitals, virtuals included. The Dyson frame
includes the 10 ionisations the calculation computed, each with its own weight.

The `--terms` table shows where the S1–C2 value comes from:

```
         n    IP (eV)     gamma      d_r d_s    1/(E_F-E)         term
         2     11.624    0.9011    -0.186136       3.4348    -0.639331
         3     12.055    0.6216     0.142211       3.2576     0.463261
         4     12.908    0.8864    -0.193857       2.9557    -0.572979
```

Three ionisations carry the pair: the sulfur lone pair (−0.64) and the ²B₂ state (−0.57)
against the weakened π₁ band (+0.46), whose contribution is smaller than full weight would give. This is the use of the Dyson frame: it tells you which
ionised states couple two atoms, and by how much once correlation is accounted for.

## 5. Reproduce the paper

```bash
python3 runs/make_pairs_table.py      # Table 1: every heavy-atom pair, both molecules
bash runs/reproduce.sh                # Tables 1 and 2, then the regression tests
```

The first prints the LaTeX rows of Table 1. Rows are symmetry-equivalent pairs, averaged, with
the spread printed as a check (0.0204 Ha⁻¹ for thiophene, 0.0006 for pyrazine).

Pyrazine's 0.0006 is at the level of the Hartree–Fock check in tutorial 02. Thiophene's
0.0204 comes from the Dyson frame: its Hartree–Fock column agrees to 0.0044 Ha⁻¹. Run in C1,
cation states of different symmetry mix slightly. The Dyson orbital of the lowest state,
nominally ²A₂, carries 0.013 on S p<sub>z</sub>, which a₂ symmetry forbids. A spread of this
size in the Dyson frame comes from the correlated states, not from the atomic basis.

The pyrazine run is the same command with `runs/pyrazine/` and `--ea-ev -0.065`.

## Where to go from here

To run your own molecule, start from `runs/thiophene/thiophene_dyson.input` and keep:

- `group = c1`
- the neutral first, with its Molden copied to `$CurrDir` and its JobMix copied to `JOB001`
- one cation root per ionisation you want, XMS-CASPT2 if the cation states mix, and its JobMix
  copied to `JOB002`
- `EJOB`, `DYSOn` and `DYSExport` in `&RASSI`

Then run the command in section 2. Check
the electron count in step 3 and the symmetry of equivalent pairs, as in tutorials 01 and 02.

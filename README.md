# Kallen

**Electron-transfer couplings from an OpenMolcas calculation, with the spectral
weights computed instead of assumed.**

If you have run CASSCF/CASPT2 with RASSI on a molecule, Kallen turns that output
into two things:

1. **The pole strength of each ionisation**, `γ_n = ‖d^n‖²` — the fraction of
   intensity the main photoelectron band retains. A one-electron picture predicts
   one band per orbital at full intensity; correlation splits that, and the
   remainder appears as shake-up satellites. `γ_n` is what is left in the main
   line, and it is what electron-momentum spectroscopy calls the spectroscopic
   factor. RASSI prints it as the Dyson intensity. Kallen checks it against the Dyson
   orbitals, pairs it with the right CASPT2 ionisation energy and carries it into item 2.
2. **An atom-to-atom electronic coupling** `G_rs`, the electronic factor of the
   non-adiabatic golden rule, summed over ionisations *weighted by those pole
   strengths* rather than by the unit weights an orbital-based Green's function
   assumes.

The practical problem it solves: computing `G_rs` normally means summing over
molecular orbitals, which silently gives every pole full weight. If correlation
has redistributed intensity — a breakdown of the orbital picture, shake-up
satellites, a contested state ordering — that assumption is wrong, and there is no
way to tell from the orbital calculation itself. Kallen takes the weights from
the ionised states you already computed.

## Install

The only requirement is **numpy**.

```bash
git clone https://github.com/branzanic/Kallen.git
cd Kallen
pip install .          # installs the `kallen` command
kallen --help
```

Without installing, `python3 kallen.py ...` from the top of the clone does the same, and
the examples and tests below use that form. Nothing else is needed: the
natural-atomic-orbital machinery ships in `kallen/nao/` (see `kallen/nao/PROVENANCE.md`).

## Tutorials

New to Kallen? Start with [`tutorials/`](tutorials/README.md): three short walkthroughs on the
calculations shipped here (O₂, pyrazine, thiophene), with every command and its real output.

## Use

Kallen has two frames. Both build the coupling between two atoms in an orthonormal
natural-atomic-orbital basis of the same construction, with the same per-type contraction
(one shared basis when the Hartree-Fock sum comes from `--hf-reference`).

### Hartree-Fock: unit weights, orbital energies as poles

```bash
python3 kallen.py hf --molden runs/pyrazine/pyrazine_dyson.scf.molden --pairs 1,4
```

One file, the `$Project.scf.molden` of an OpenMolcas `&SCF` run (RHF or UHF). The NAO
basis is built from the SCF density, every canonical orbital enters with unit weight,
and E_F is the midgap. `--window` restricts the sum (`all` by default, or for example
`HOMO-10:LUMO+10`); `--terms` lists every orbital's contribution.

### Dyson: computed weights, CASPT2 poles

Three files, all produced by a single OpenMolcas job:

| file | carries |
|---|---|
| `$Project.rasscf.molden` of the **neutral** | defines the NAO basis |
| `$Project.dys.molden.SF.1` | the Dyson orbitals — the weights |
| the OpenMolcas output | the CASPT2 poles |

```bash
python3 kallen.py dyson \
    --reference     runs/thiophene/thiophene_neutral.rasscf.molden \
    --dyson         runs/thiophene/thiophene_dyson.dys.molden.SF.1 \
    --output        runs/thiophene/thiophene_dyson.log \
    --poles         best \
    --hf-reference  runs/thiophene/thiophene_dyson.scf.molden \
    --ea-ev         -1.15 \
    --pairs         1,2 --terms
```

`--hf-reference` adds the unit-weight orbital sum from the same run's `&SCF` step,
expressed in the CASSCF reference's NAO basis and evaluated at the same E_F. The two
numbers then share basis and E_F, and differ in the weights, the poles and the states
summed (the orbital sum includes the virtual orbitals). `--hf-window` sets its orbital window. Omitting
`--pairs` evaluates every atom pair carrying valence NAOs. The form without a subcommand
(`kallen.py --reference ... --dyson ... --output ...`) still runs the Dyson frame.

## Reading the OpenMolcas output

Kallen handles the points below itself. They matter to anyone reading the same files with
their own scripts: missing any of them gives wrong numbers without an error.

- **Deck.** `group=c1` is required (Kallen needs a fixed AO ordering and atom numbering),
  `JOB001` must be the neutral, and the neutral's `$Project.rasscf.molden` must be saved
  (`>>COPY ... $CurrDir/...`) before the cation `&RASSCF` overwrites it. Tutorial 03 goes through the deck step by
  step.
- **Dyson orbitals are not renormalised**, because the squared norm of each is the weight
  γ_n. RASSI writes the same number as the Molden `Occup=` field (`DYSNORM` in
  `src/rassi/dysnorm.f`).
- **Ionisation energies come from the CASPT2 energies in the output**, because the Molden
  `Ene=` field holds the binding energy rounded to four decimals (`F10.4`,
  `src/property_util/molden_dysorb.F90`).
- **JobMix, not JobIph.** RASSI reads the JobMix files with `EJOB`, so each Dyson orbital
  belongs to the zeroth-order function of an XMS-CASPT2 state and pairs with that state's
  energy. From the RASSCF JobIph files RASSI gives the Dyson orbitals of the CASSCF states
  instead, which XMS-CASPT2 mixes and reorders (in thiophene the sulfur lone pair falls below
  the π₁ band). For such a run Kallen rotates the orbitals with the eigenvectors CASPT2 prints
  under `In terms of the input states`, which reproduces the JobMix result
  (`tests/test_rotation.sh`).
- **Energies are read per `&CASPT2` block** (`--poles best`). A single-root block prints no
  multistate line (`IFMSCOUP`), so collecting `XMS-CASPT2 Root` lines would miss the neutral
  and shift every ionisation energy by one state.
- **The NAOs are built from the occupation-weighted density** P = C diag(n) Cᵀ of the CASSCF
  natural orbitals. A cut at occupation ≥ 1 would discard 0.22 electrons (thiophene) and 0.27
  (pyrazine).
- **Atom-pair products are formed over the valence NAOs, type by type**,
  Σ_t d_{r,t} d_{s,t}. Cross terms such as an s NAO on one atom with an in-plane p NAO on the
  other change sign between symmetry-equivalent pairs and would split the four N–C pairs of
  pyrazine.

## Reproducing the published numbers

`runs/` contains the complete OpenMolcas inputs and outputs for both worked
examples, so they can be rerun from a clone:

```bash
bash tests/test_o2.sh              # the O2 regression
bash tests/test_rotation.sh        # JobIph orbitals rotated = JobMix/EJOB run
bash tests/test_worked_examples.sh # thiophene and pyrazine, Dyson frame
bash tests/test_hf.sh              # pyrazine, Hartree-Fock frame
python3 runs/all_pairs.py          # G_rs for every single atom pair, both frames
```

`runs/*/*_dyson.input` are the decks as run; re-running them with `pymolcas`
regenerates the outputs from scratch.

## What is in `kallen/nao/`

The OpenMolcas projection of HERMES: the natural-atomic-orbital construction, the Molden
reader, the per-atom coefficient organiser and the OpenMolcas reader, extracted from the
HERMES source by `tools/vendor_from_hermes.py`. An orthonormal, atom-resolved basis is
what `G_rs` between two *atoms* requires: in a raw atomic-orbital expansion the per-atom
coefficients depend on the basis set and do not separate.

The files are generated, not Kallen's own code, so they are not edited here.
`kallen/nao/PROVENANCE.md` lists what is taken from where, and
`HERMES_ROOT=/path/to/HERMES bash tests/test_vendor.sh` reports any drift from upstream
(HERMES is not yet public; without it the test skips).
Nothing that reads Turbomole, ORCA or Gaussian output is included.

## Licence

MIT. The generated modules in `kallen/nao/` are MIT by the same author.

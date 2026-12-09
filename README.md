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

Points about the deck that fail silently if missed are documented in the deck
comments (`runs/thiophene/thiophene_dyson.input`) and in the paper's SI: `group=c1` is required; `JOB001` must be
the neutral; RASSI should read the JobMix files that CASPT2 writes, with `EJOB`, so that
each Dyson orbital belongs to the multistate CASPT2 state whose energy it is paired with
(from JobIph files Kallen rotates the CASSCF-state orbitals into those states, checked by
`tests/test_rotation.sh`); and the Dyson amplitudes must **not** be renormalised on read,
because their squared norms *are* the pole strengths.

## Reproducing the published numbers

`runs/` contains the complete OpenMolcas inputs and outputs for both worked
examples, so every number in the paper can be regenerated from a clone:

```bash
bash runs/reproduce.sh             # Tables 1 and 2 of the paper, then the regressions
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

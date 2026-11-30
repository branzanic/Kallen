# Kallen tutorials

Three short tutorials. Each is built on calculations that ship with this repository, so every
command runs as written and every number shown is one you will get back.

| | tutorial | molecule | what you learn |
|---|---|---|---|
| 01 | [First run](01_first_run_o2.md) | O₂ | the files Kallen reads, a Dyson-frame run, how to read every block of the output |
| 02 | [The Hartree–Fock frame](02_hartree_fock_frame.md) | pyrazine | `kallen hf` on an SCF Molden file, which orbitals carry a pair, the orbital window, a symmetry check |
| 03 | [The Dyson frame: thiophene](03_dyson_frame_thiophene.md) | thiophene | a production deck, pole strengths, both frames side by side, reproducing Table 1 of the paper |

Run every command from the top of the repository. The only requirement is numpy.
OpenMolcas is needed only to regenerate the inputs, and the tutorials say where.

## What Kallen computes, in one paragraph

Kallen computes propagator elements G<sub>rs</sub> between atoms r and s. A propagator
element measures how strongly an electron added at one atom is felt at the other, through the
states of the molecule. Kallen evaluates it in two frames:

- **Hartree–Fock frame.** A sum over molecular orbitals, each with weight 1:
  G<sub>rs</sub> = Σ<sub>k</sub> C<sub>rk</sub> C<sub>sk</sub> / (E<sub>F</sub> − ε<sub>k</sub>)
- **Dyson frame.** A sum over the ionised states computed with CASSCF/CASPT2, each weighted by
  how much one-electron character it keeps:
  G<sub>rs</sub> = Σ<sub>n</sub> d<sub>r</sub><sup>(n)</sup> d<sub>s</sub><sup>(n)</sup> / (E<sub>F</sub> + IP<sub>n</sub>)

Both are evaluated in the same atom-centred basis (natural atomic orbitals), so the numbers are
directly comparable.

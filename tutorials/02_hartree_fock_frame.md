# Tutorial 02 — The Hartree–Fock frame: pyrazine

**Goal:** compute propagator elements from an ordinary SCF calculation, see which orbitals carry a
pair, and see why the orbital window matters.

**Time:** five minutes. **Needs:** numpy.

The Hartree–Fock frame needs one file: the Molden file that `&SCF` writes. Every orbital,
occupied and virtual, enters with weight 1:

G<sub>rs</sub> = Σ<sub>k</sub> C<sub>rk</sub> C<sub>sk</sub> / (E<sub>F</sub> − ε<sub>k</sub>)

Pyrazine (C₄H₄N₂, a benzene ring with two N atoms facing each other) is a good test because its
symmetry tells you in advance which pairs must agree. Atoms 1 and 4 are the nitrogens, 2, 3, 5
and 6 the carbons.

---

## 1. Run it

```bash
python3 kallen.py hf --molden runs/pyrazine/pyrazine_dyson.scf.molden \
                     --pairs "1,2 1,6 3,4 4,5 1,4 2,5 3,6"
```

```
  SCF Molden     : runs/pyrazine/pyrazine_dyson.scf.molden
  atoms / AOs    : 10 / 104
  NAO basis      : built from the SCF density

  spin           : restricted
  orbitals       : 104, HOMO = 21, LUMO = 22 (1-based)
  window         : MOs 1-104 (104 orbitals)
  E_F            : -0.132350 Ha (midgap)
  nearest orbital: 6.105 eV away

      pair    G_rs (1/Ha)   largest term   from orbital
--------------------------------------------------------
   1-2           1.279696       0.744152           LUMO
   1-6           1.280291       0.744145           LUMO
   3-4           1.280290       0.744142           LUMO
   4-5           1.279696       0.744150           LUMO
   1-4          -1.911787      -1.286729           LUMO
   2-5          -2.095778      -1.111025           HOMO
   3-6          -2.095806      -1.111022           HOMO
```

- **window** is the range of orbitals summed over. The default is all of them.
- **E<sub>F</sub>** defaults to the middle of the HOMO–LUMO gap. Use `--ef` to set it yourself.
- An unrestricted (UHF) Molden file gives one block per spin, α and β.

## 2. A free correctness check: symmetry

The four N–C bonds (1–2, 1–6, 3–4, 4–5) are equivalent by symmetry, and so are the two C–C para
pairs (2–5, 3–6). Their values agree to within 0.0006 Ha⁻¹ of each other. The calculation ran in
C1, never told the symmetry, so this agreement is a real test of the basis construction, not
something imposed. Do this check on every new molecule that has symmetry. In the Hartree–Fock
frame a disagreement in the second decimal means something is wrong. The Dyson frame also
inherits any symmetry breaking of the correlated states (tutorial 03).

## 3. Which orbitals carry a pair: `--terms`

```bash
python3 kallen.py hf --molden runs/pyrazine/pyrazine_dyson.scf.molden --pairs 1,4 --terms
```

This prints all 104 terms for N1–N4, in orbital order. The largest, sorted by size:

```
              MO   eps (eV)      C_r C_s    1/(E_F-e)         term
            LUMO      2.503     0.288678      -4.4573    -1.286729
          HOMO-2    -11.761    -0.354585       3.3350    -1.182542
          HOMO-3    -13.565     0.354519       2.7311     0.968233
          HOMO-1    -11.119    -0.259130       3.6199    -0.938026
          HOMO-5    -15.524     0.197620       2.2823     0.451034
          HOMO-8    -19.048     0.197866       1.7616     0.348571
         HOMO-10    -24.082    -0.206167       1.3286    -0.273921
          LUMO+6      8.925    -0.124854      -2.1723     0.271216
```

Each term is the orbital's amplitude on N1 times its amplitude on N4 (C<sub>r</sub>C<sub>s</sub>),
divided by its distance from E<sub>F</sub>. Read the sign rule from the table: an occupied
orbital (ε below E<sub>F</sub>) contributes with the sign of C<sub>r</sub>C<sub>s</sub>, a virtual
one with the opposite sign. The LUMO, three occupied orbitals below the HOMO, and terms of both
signs all matter. No single orbital tells the story.

## 4. The window matters

```bash
for w in HOMO:LUMO HOMO-5:LUMO+5 all; do
  python3 kallen.py hf --molden runs/pyrazine/pyrazine_dyson.scf.molden --pairs 1,4 --window $w | grep " 1-4"
done
```

| window | orbitals | G<sub>14</sub> (Ha⁻¹) |
|---|---|---|
| `HOMO:LUMO` | 2 | −1.287 |
| `HOMO-5:LUMO+5` | 12 | −2.227 |
| `all` | 104 | −1.912 |

Cutting the sum changes the answer by tens of percent, and not monotonically: the twelve-orbital
window overshoots the full result. Use the full spectrum unless you have tested that a smaller
window has converged for the pairs you care about. Windows accept `all`, `start:end` (1-based MO
numbers) or `HOMO-n:LUMO+m`.

## 5. Check

```bash
bash tests/test_hf.sh
```

It compares a full pyrazine run with `tests/EXPECTED_hf_pyrazine.txt`.

**Next:** [Tutorial 03](03_dyson_frame_thiophene.md) puts the two frames side by side on
thiophene, where they disagree.

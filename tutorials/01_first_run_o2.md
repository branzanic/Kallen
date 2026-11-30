# Tutorial 01 — First run: O₂

**Goal:** run Kallen once on a small, complete example and understand every line it prints.

**Time:** five minutes. **Needs:** numpy. OpenMolcas only if you want to regenerate the inputs.

O₂ is the smallest molecule where the one-electron picture visibly fails. Its ground state has
two unpaired electrons in a pair of degenerate π\* orbitals, and some of its ionisations lose most
of their one-electron character. There is a single atom pair, O1–O2.

---

## 1. The files

Everything is in `examples/`:

| file | made by | what Kallen takes from it |
|---|---|---|
| `o2_dyson.input` | you | the OpenMolcas deck (read it, it is commented) |
| `o2_neutral.rasscf.molden` | `&RASSCF` on the neutral | the natural orbitals and occupations of the neutral, which define the atomic basis |
| `o2_dyson.dys.molden.SF.1` | `&RASSI` with `DYSOn` / `DYSExport` | the Dyson orbitals, one per ionisation |
| `o2_dyson.openmolcas.out.gz` | the whole run | the ionisation energies, at full precision |
| `o2_anion.out` | `o2_anion_svp.input` | the anion energy, which gives the electron affinity |

The reference must be the **neutral** molecule. The deck runs `&RASSCF` three times, the neutral
and then the doublet and quartet cations, and OpenMolcas writes `$Project.rasscf.molden` for
each, so the file with that name in your run directory belongs to the last *cation*. The deck
saves the neutral one under its own name with
`>>COPY $Project.rasscf.molden $CurrDir/o2_neutral.rasscf.molden`. Without `$CurrDir` the copy
would land in the work directory, `$MOLCAS_WORKDIR/o2_dyson/`.

## 2. Run it

```bash
gunzip -c examples/o2_dyson.openmolcas.out.gz > o2_dyson.out

python3 kallen.py dyson \
    --reference    examples/o2_neutral.rasscf.molden \
    --dyson        examples/o2_dyson.dys.molden.SF.1 \
    --output       o2_dyson.out \
    --anion-output examples/o2_anion.out \
    --pairs 1,2 --terms
```

`--pairs 1,2` names atoms by their position in the Molden file, counting from 1. Leave it out and
Kallen prints every pair. `--terms` prints each contribution to the sum, not only the total.

## 3. Read the output, block by block

### Steps 1–4: the atomic basis

```
3. Occupation-weighted density P = C diag(n) C.T
   sum(occupations) = 16.0000 electrons
   7 orbitals with fractional occupation (range 0.04498–1.99698)
   tr(S P) = 16.0000   (must equal sum(occupations))
```

Kallen builds the density of the neutral from its CASSCF natural orbitals, fractional
occupations included, and constructs natural atomic orbitals from it. Two checks are worth a
glance on every run:

- **The electron count.** 16 for O₂. If it shows 15, you passed the cation's Molden file
  (section 1).
- **`tr(S P)` equals the sum of occupations.** If not, the basis was read wrongly.

### Step 6: pole strengths

```
6. Pole strengths (squared norms — NOT normalised away):
   orbital 1:  ||d||^2 = 0.89659   Occup= 0.89659
   orbital 2:  ||d||^2 = 0.89659   Occup= 0.89659
   orbital 3:  ||d||^2 = 0.21718   Occup= 0.21718
   orbital 4:  ||d||^2 = 0.21718   Occup= 0.21718
   orbital 5:  ||d||^2 = 0.93455   Occup= 0.93455
   orbital 6:  ||d||^2 = 0.93455   Occup= 0.93455
   orbital 7:  ||d||^2 = 0.92935   Occup= 0.92935
   sum of pole strengths = 5.0260  (must be <= n_electrons)
```

`Occup=` is the same number as RASSI writes it into the Molden file. Kallen flags any mismatch.

The squared length of a Dyson orbital, γ<sub>n</sub> = ‖d<sup>(n)</sup>‖², is the **pole
strength**. It is the share of the ionisation that looks like "remove one electron from one
orbital". In photoelectron spectroscopy it is the intensity left in the main band. The rest
moves into satellite bands.

A Hartree–Fock calculation gives every ionisation a pole strength of exactly 1. Here the pair at
17.66 eV keeps only 0.217: almost four fifths of that ionisation is not one-electron at all.
Kallen keeps these weights. Never renormalise Dyson orbitals before passing them on.

### Step 7: ionisation energies

```
7. Poles from 'caspt2' in the Molcas output (NOT from the Molden Ene= field)...
   neutral (state 1) = -149.83292034 Ha
   orbital -> state   Molden BE      CASPT2 pole
      1    ->   2       10.841 eV      12.120 eV
      ...
   degenerate multiplets (labels arbitrary within each, only the group total is basis-independent):
     orbitals [1, 2] -> states [2, 3]   pole 12.120 eV   summed strength 1.79319
   ...
   assignment agrees with the RASSI table: states [2, 3, 4, 5, 8, 9, 10]
```

The ionisation energies are differences of CASPT2 state energies, read from the output at full
precision. The Molden file also carries an energy for each Dyson orbital, but OpenMolcas writes it
with four decimals in Hartree, so Kallen does not take the energies from it. It uses it only to
match each orbital to its state. `--poles` chooses the level:
`caspt2` (state-specific energies, the default), `rasscf`, `mscaspt2`, or `best` (per
`&CASPT2` block, multistate where the block has it). Use `best` for any deck with MS- or
XMS-CASPT2: `mscaspt2` needs every block to be multistate and stops on decks whose neutral is a
single root, as here. For this JobIph run the Molden BE above is the CASSCF binding energy,
after a JobMix/EJOB run it is the CASPT2 one (tutorial 03). This run's
RASSI read the JobIph files, so its Dyson orbitals belong to the CASSCF states. Multistate
energies belong to the MS-CASPT2 roots, which mix those states, so with `--poles best`
Kallen first rotates the orbitals into the roots, using the eigenvectors in the output.
`tests/test_rotation.sh` checks that this reproduces RASSI run on the JobMix files
(`examples/o2_jobmix.*`).

Degenerate ionisations come in groups. The split of strength *within* a group is arbitrary, and
only the group total means anything. Kallen checks its state assignment against the RASSI table
and says so.

### Summary and result

```
  poles retained : 7  (caspt2)
  E_F            : -0.193556 Ha   (computed: -(IP+EA)/2, EA from --anion-output)
  nearest pole   : 6.853 eV away
  SUM gamma_n    : 5.0260

      pair    G_rs (1/Ha)   largest term  from IP (eV)
--------------------------------------------------------
   1-2          -1.379516      -1.778612        12.120
         n    IP (eV)     gamma      d_r d_s    1/(E_F-E)         term
         0     12.120    0.8966    -0.447952       3.9705    -1.778612
         1     12.120    0.8966    -0.447952       3.9705    -1.778611
         2     17.655    0.2172     0.108311       2.1965     0.237907
         3     17.655    0.2172     0.108311       2.1965     0.237908
         4     16.543    0.9346     0.466080       2.4131     1.124709
         5     16.543    0.9346     0.466080       2.4131     1.124709
         6     17.887    0.9294    -0.253926       2.1562    -0.547525
```

- **E<sub>F</sub>** is the energy at which the propagator is evaluated, placed midway between the
  first ionisation energy and the electron affinity: E<sub>F</sub> = −(IP<sub>1</sub> + EA)/2.
  The ionisations alone cannot place it, so Kallen asks for the affinity, as `--anion-output`
  (here), `--anion-energy`, or `--ea-ev`. It stops with an error rather than guess.
- **nearest pole** is the distance from E<sub>F</sub> to the closest ionisation. A propagator
  element blows up near a pole, so a small number here is a warning.
- **The terms.** Each row is one ionisation:
  d<sub>r</sub>d<sub>s</sub> (the Dyson orbital on O1 times on O2, which already carries its
  pole strength) × 1/(E<sub>F</sub> − E). The terms add up to G<sub>12</sub> = −1.380 Ha⁻¹.
  The π pair at 12.12 eV dominates, partly cancelled by the pair at 16.54 eV.

## 4. Check your installation

```bash
bash tests/test_o2.sh
```

It reruns exactly this example and compares with `examples/EXPECTED.txt`. The reference numbers
come from current OpenMolcas. Molcas 8.6 gives pole strengths about 0.3% lower and will not match.

## 5. Regenerate the inputs (optional)

The decks read `o2.xyz` from the current directory, so run them in a directory of their own:

```bash
mkdir o2_run && cp examples/o2_dyson.input examples/o2_anion_svp.input examples/o2.xyz o2_run/
cd o2_run
export MOLCAS_WORKDIR=$PWD/scratch
pymolcas -f o2_dyson.input                   # ~15 s on 4 threads, writes o2_dyson.log
pymolcas o2_anion_svp.input > o2_anion.out
ls o2_neutral.rasscf.molden                    # the neutral reference (section 1)
```

The Dyson file this produces is identical, byte for byte, to the one in `examples/`.

**Next:** [Tutorial 02](02_hartree_fock_frame.md) computes the same kind of number from a plain
Hartree–Fock calculation.

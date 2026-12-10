Kallen worked examples (OpenMolcas 2027 contribution, Tables 1 and 2)

Unpack inside a clone of https://github.com/branzanic/Kallen and run the commands
of the SI (Listing 2), or the tutorials in tutorials/.

For each molecule (thiophene, pyrazine) the archive holds:
  *_opt.input, *_opt.Opt.xyz          geometry optimisation deck and result (B3LYP/cc-pVDZ)
  *_dyson.input, *_dyson.log          production deck (RHF, SA-CASSCF, XMS-CASPT2, RASSI/DYSOn on the JobMix with EJOB) and output
  *_neutral.rasscf.molden             CASSCF natural orbitals of the neutral (defines the NAO basis)
  *_dyson.dys.molden.SF.1             RASSI Dyson orbitals of the XMS-CASPT2 states (weights = squared norms)
  *_dyson.scf.molden                  &SCF orbitals (Hartree-Fock frame)
Requirements: Python 3 and NumPy. Re-running the decks with pymolcas regenerates the outputs.

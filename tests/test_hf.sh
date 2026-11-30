#!/usr/bin/env bash
# Regression on the Hartree-Fock route: unit-weight orbital G_rs from the pyrazine &SCF
# Molden, NAO basis built from the SCF density, full spectrum, midgap E_F.
set -u
cd "$(dirname "$0")/.."
got=$(mktemp)
python3 -m kallen hf --molden runs/pyrazine/pyrazine_dyson.scf.molden \
                     --pairs "1,2 1,4 2,3 2,5 1,7" 2>&1 | sed -n '/spin/,$p' > "$got"
if diff -q tests/EXPECTED_hf_pyrazine.txt "$got" > /dev/null; then
  echo "  PASS  HF pyrazine reproduces tests/EXPECTED_hf_pyrazine.txt"; rc=0
else
  echo "  FAIL  HF pyrazine differs"; diff tests/EXPECTED_hf_pyrazine.txt "$got" | head -20; rc=1
fi
rm -f "$got"
exit $rc

#!/usr/bin/env bash
# Regenerate Tables 1 and 2 of the OpenMolcas 2027 contribution from the OpenMolcas
# outputs in runs/. Run from anywhere inside a clone of the Kallen repository.
set -eu
cd "$(dirname "$0")/.."

echo "== Table 1: both frames for every heavy-atom pair, averaged over symmetry orbits"
python3 runs/make_pairs_table.py

for m in thiophene pyrazine; do
  case $m in thiophene) ea=-1.15 ;; pyrazine) ea=-0.065 ;; esac
  echo
  echo "== Table 2 ($m): XMS-CASPT2 ionisation energies and Dyson weights"
  python3 kallen.py dyson --reference runs/$m/${m}_neutral.rasscf.molden \
                          --dyson     runs/$m/${m}_dyson.dys.molden.SF.1 \
                          --output    runs/$m/${m}_dyson.log \
                          --poles best --ea-ev $ea --pairs 1,2 \
    | sed -n '/^6\. Pole strengths/,/^8\./p'
done

echo
echo "== the same numbers, checked against stored references"
bash tests/test_worked_examples.sh
bash tests/test_hf.sh

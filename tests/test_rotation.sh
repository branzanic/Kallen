#!/usr/bin/env bash
# Regression: Dyson orbitals of CASSCF states (RASSI on the RASSCF JobIph files),
# rotated into multistate CASPT2 roots, must reproduce RASSI on the CASPT2 JobMix
# files with EJOB.
#
#   O2 (plain MS-CASPT2, doublets and quartets): examples/o2_dyson.* is the JobIph run,
#     examples/o2_jobmix.* the same deck on JobMix. Checked on the printed output and,
#     root by root, on the rotated orbitals themselves: within the degenerate Pi pairs
#     the printed G_rs cannot see a wrong labelling, the orbitals can.
#   Thiophene and pyrazine (XMS-CASPT2, where the roots come out reordered): the
#     JobIph runs of 2026-09-23 in tests/jobiph/ must give tests/EXPECTED_<mol>.txt,
#     which the JobMix runs in runs/ produce.
set -u
cd "$(dirname "$0")/.."
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
fail=0
gunzip -c examples/o2_dyson.openmolcas.out.gz  > "$T/jobiph.out"
gunzip -c examples/o2_jobmix.openmolcas.out.gz > "$T/jobmix.out"

run() {
  python3 kallen.py dyson --reference examples/o2_neutral.rasscf.molden \
                          --dyson "$1" --output "$2" \
                          --anion-output examples/o2_anion.out \
                          --poles best --pairs 1,2 --terms 2>&1 | sed -n '/poles retained/,$p'
}
run examples/o2_dyson.dys.molden.SF.1  "$T/jobiph.out" > "$T/rotated.txt"
run examples/o2_jobmix.dys.molden.SF.1 "$T/jobmix.out" > "$T/jobmix.txt"
if [ -s "$T/rotated.txt" ] && diff -q "$T/rotated.txt" "$T/jobmix.txt" >/dev/null; then
  echo "  PASS  O2: rotated JobIph output = JobMix/EJOB output"
else
  echo "  FAIL  O2: rotated JobIph output differs from the JobMix/EJOB output"
  diff "$T/rotated.txt" "$T/jobmix.txt" | head -20; fail=1
fi

python3 - "$T/jobiph.out" "$T/jobmix.out" <<'PY' || fail=1
import io, sys, contextlib
import numpy as np
sys.path.insert(0, ".")
from kallen.nao.molcas import compute_nao_from_molcas
def dyson(dys, out):
    with contextlib.redirect_stdout(io.StringIO()):
        r = compute_nao_from_molcas("examples/o2_neutral.rasscf.molden", dys, out, pole_source="best")
    return np.asarray(r["C_nao"]), np.asarray(r["pole_strengths"])
Dr, gr = dyson("examples/o2_dyson.dys.molden.SF.1", sys.argv[1])
Dm, gm = dyson("examples/o2_jobmix.dys.molden.SF.1", sys.argv[2])
assert Dr.shape == Dm.shape, (Dr.shape, Dm.shape)
# Orbital signs are arbitrary. Roots with gamma ~ 1e-5 mix in states RASSI did not
# export, so they agree only to that level (the reader warns about them).
worst = max(min(np.linalg.norm(Dr[:, k] - Dm[:, k]), np.linalg.norm(Dr[:, k] + Dm[:, k]))
            / np.linalg.norm(Dm[:, k]) for k in range(Dm.shape[1]) if gm[k] > 1e-3)
if worst < 1e-6:
    print(f"  PASS  O2: rotated orbitals = JobMix orbitals root by root (max rel. diff {worst:.1e})")
else:
    print(f"  FAIL  O2: rotated orbitals differ from JobMix root by root (max rel. diff {worst:.1e})")
    sys.exit(1)
PY

for m in thiophene pyrazine; do
  case $m in thiophene) pair=1,2; ea=-1.15 ;; pyrazine) pair=1,4; ea=-0.065 ;; esac
  gunzip -c tests/jobiph/$m/${m}_dyson.log.gz > "$T/$m.log"
  python3 kallen.py dyson --reference runs/$m/${m}_neutral.rasscf.molden \
                          --dyson tests/jobiph/$m/${m}_dyson.dys.molden.SF.1 \
                          --output "$T/$m.log" --poles best --ea-ev $ea --pairs $pair --terms 2>&1 \
    | sed -n '/poles retained/,$p' > "$T/$m.txt"
  if diff -q tests/EXPECTED_$m.txt "$T/$m.txt" >/dev/null; then
    echo "  PASS  $m: rotated XMS JobIph run reproduces tests/EXPECTED_$m.txt"
  else
    echo "  FAIL  $m: rotated XMS JobIph run differs from tests/EXPECTED_$m.txt"
    diff tests/EXPECTED_$m.txt "$T/$m.txt" | head -10; fail=1
  fi
done
exit $fail

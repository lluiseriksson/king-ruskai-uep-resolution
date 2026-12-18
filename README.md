# Refutation and Operational Characterization of the King-Ruskai U_EP = C_EP Conjecture

Author: Lluis Eriksson  
License: MIT

This repository contains the manuscript (`paper/main.tex`, `paper/main.pdf`) and automated verification artifacts for *Refutation and Operational Characterization of the King-Ruskai $U_{EP} = C_{EP}$ Conjecture*, resolving the conjecture of King and Ruskai (*J. Math. Phys.* 42, 87-98, 2001; `arXiv:quant-ph/0004062v2`, Theorem 11 and Section 2.3) and the companion questions of Ruskai (*J. Math. Phys.* 43, 4358-4375, 2002; `arXiv:quant-ph/0205064v2`, Section 7.4, Eq. (61)).

## Verification Coverage and CI Jobs

GitHub Actions (`.github/workflows/ci.yml`) runs three independent jobs on every push:

1. **`python-verify`**:
   - `python verify/verify_zero_float.py`: zero-float exact arithmetic using Python `int` and `fractions.Fraction` (`AST_AUDIT: (0, 0, 0)`). Verifies exact $2 \times 2$ trine matrices over $\mathbb{Q}(\sqrt{3})$, $6$-state Pauli-MUB matrices over $\mathbb{Q}[i]$, rational regular-simplex matrices for $D \in \{3, 4, 5, 6, 7, 8, 10, 20\}$, weighted $2$-design effects for $d \in \{2, 3, 4\}$ on a full $d^2$-element spanning Hermitian basis of $M_d$, and all $12$ qutrit MUB projectors over $\mathbb{Q}(\omega_3)$ on a full $9$-element basis of $M_3$. Certifies all numerical constants via rational $\operatorname{artanh}(y)$ intervals ($|y| < 1$ with explicit geometric tail bounds) using nearest rounding within $\frac{1}{2} \cdot 10^{-12}$ for exact values, directed ceiling rounding for upper bounds, and directed floor rounding for lower bounds, and checks exact string equality against committed `verify/constants_certified.json` (use `--regenerate` only to regenerate the file).
   - `python verify/hp_check.py`: 50-digit `mpmath` spot checks (`HP_ALL_PASS`) on finite grids of the calculus lemmas, outward-rounded inequalities in `verify/constants_certified.json`, the matching upper bound $U_{EP}/C_{EE} \le d + 1$, and the Remark 5 fixed-state Petz-dual non-unital qubit channel example.
   - `python verify/check_parity.py`: machine-checks digit-for-digit parity of every high-precision decimal ($\ge 6$ decimal places) in `paper/main.tex` against `verify/constants_certified.json`, plus dash and author-name hygiene.
   - `pytest -W error -v`: regression suite (`tests/test_king_ruskai_uep.py`) testing Petz duality, the covariance-free instrument relative-entropy identity on an asymmetric non-covariant POVM, matching upper bounds, and sampled negative controls.

2. **`lean-verify`**:
   - `lean/KingRuskaiUEP.lean` and `lean/AuditAxioms.lean`: constructive `Init`-only Lean 4.36.0 (`-DwarningAsError=true`, zero `sorry`, `admit`, or `native_decide`, axioms $\subseteq \{\texttt{propext}, \texttt{Quot.sound}\}$).
   - **Honest scope:** Lean formalizes *only* the 19 exact `Nat` and `Int` arithmetic and algebraic cores listed in Table 2 of the paper. It does *not* formalize quantum channels, POVMs, density operators, entropy, interval logarithms, or the BSST theorem, which are proved analytically in Sections 2 to 4 of the manuscript.

3. **`latex-verify`**:
   - Compiles `paper/main.tex` three times with `pdflatex -interaction=nonstopmode -halt-on-error` and fails if `main.log` contains any LaTeX/package/class warning, overfull or underfull box, or undefined reference.

## Reproducing Locally

```bash
python verify/verify_zero_float.py
python verify/hp_check.py
python verify/check_parity.py
pytest -W error -v
(cd lean && lake build && lake env lean AuditAxioms.lean)
(cd paper && pdflatex -interaction=nonstopmode -halt-on-error main.tex)
```

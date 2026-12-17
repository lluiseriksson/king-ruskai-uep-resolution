# Refutation and Operational Characterization of the King-Ruskai $U_{EP} = C_{EP}$ Conjecture

**Author:** Lluis Eriksson

This repository contains the complete manuscript, exact zero-float verification, 50-digit `mpmath` high-precision check, `pytest` adversarial test suite, and constructive `Init`-only Lean 4.36.0 formalization resolving the King and Ruskai (*J. Math. Phys.* 42, 87-98, 2001; `arXiv:quant-ph/0004062v2`) conjecture $U_{EP}(\Phi) = C_{EP}(\Phi)$ and the companion operational interpretation question highlighted by Ruskai (*J. Math. Phys.* 43, 4358-4375, 2002; `arXiv:quant-ph/0205064v2`).

## Main Results
- **Theorem 1 (Operational Identity, Petz Duality, Commutativity Sufficiency):** $U_{EP}(\Phi) = \sup_{\mathcal{M}} C_{\mathrm{EA}}(\mathcal{M} \circ \Phi)$ is the exact single-letter entanglement-assisted classical capacity under product measurements; $\sup_{\mathcal{M}} U(\rho, \mathcal{M}; \Phi) = \chi_{\Phi(\rho)}(\widetilde{\Phi}_\rho)$ for every faithful $\rho$ with $\Phi(\rho) > 0$; and $U(\rho, \mathcal{M}; \Phi) \le C_{EP}(\Phi)$ whenever $\{\widehat{\Phi}(E_b)\}$ mutually commute (including every two-outcome POVM).
- **Theorem 2 (All Unital Qubit Channels):** $U_{EP}(\Phi) = C_{EP}(\Phi) = \log 2 - H_2((1 + \lambda_{\max}(\Phi))/2)$ for every unital qubit channel $\Phi : M_2 \to M_2$.
- **Theorem 3 (Refutation in All Dimensions $D \ge 3$ and All Rectangular Pairs $d_{\mathrm{in}} \ge 2, d_{\mathrm{out}} \ge 3$):** Exact counterexamples via $\Phi_{\mathrm{trine}} : M_2 \to M_3$ ($U_{EP} = \log 2 > \log(3/2) = C_{EE}$) and the unital square regular-simplex family $\Phi_D : M_D \to M_D$ ($D \ge 3$) with $U_{EP}(\Phi_D) = \log(D-1)$ and $C_{EE}(\Phi_D) = \max\{\log(D/2), \frac{D-2}{D}\log(D-1)\} < \log(D-1)$ (sharp regime switch between $D = 6$ and $D = 7$).
- **Theorem 4 (Unbounded Linear Separation Ratio):** Explicit weighted complex projective $2$-design channels $\Psi_{d,\epsilon} : M_d \to M_{d+4^d}$ ($d \ge 2$) achieve $U_{EP}/C_{EE} \to d + 1$ as $\epsilon \to 0^+$, and unital square MUB channels $\widetilde{\Psi}_{q,\epsilon} : M_{q(q+1)} \to M_{q(q+1)}$ achieve $\Theta(\sqrt{D})$ ratio scaling in ambient square dimension $D = q(q+1)$.

## Reproduction
```bash
python3 verify/verify_zero_float.py
python3 verify/hp_check.py
pytest -W error -v
cd lean && lake build && lake env lean AuditAxioms.lean
```

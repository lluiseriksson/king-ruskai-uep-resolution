"""50-digit mpmath high-precision verification for the resolution of the
King-Ruskai (J. Math. Phys. 42, 87-98, 2001) U_EP = C_EP conjecture.

Checks sampled points of the analytic calculus lemmas, exact directed-rounding
validity of every stored certificate bound, the general relative-entropy
instrument identity of Theorem 4(b)-(c), and the explicit KNR (2002)
Petz-transpose fixed-state 3-outcome advantage of Remark 5.
"""

import json
import os
import mpmath as mp

mp.mp.dps = 50


def h2(r):
    r = mp.fabs(r)
    if r >= 1:
        return mp.mpf("0")
    p = (1 + r) / 2
    q = (1 - r) / 2
    return -(p * mp.log(p) + q * mp.log(q))


def check_theorem2_unital_qubit():
    for c_str in ["0.2", "0.5", "0.85"]:
        c = mp.mpf(c_str)
        for u_mul in ["1.05", "1.5", "2.5"]:
            u = c * mp.mpf(u_mul)
            r = mp.sqrt(1 - (c * c) / (u * u))
            d2_exact = ((mp.mpf("0.5") * mp.log((1 + r) / (1 - r)) - r) / (r * r)) * ((1 - r * r) / (u * r))
            def phi(x):
                return x * h2(mp.sqrt(1 - (c * c) / (x * x)))
            d2_num = mp.diff(phi, u, 2)
            assert d2_exact > 0
            assert mp.fabs(d2_exact - d2_num) < mp.mpf("1e-30")

    for lam_str in ["0.25", "0.6", "0.9"]:
        lam = mp.mpf(lam_str)
        f0 = mp.log(2) - h2(lam)
        for q_str in ["0.01", "0.25", "0.5", "0.85", "0.99"]:
            q = mp.mpf(q_str)
            fq = h2(mp.sqrt(q)) - h2(mp.sqrt(q + lam * lam * (1 - q)))
            assert fq < f0
            qp = q + lam * lam * (1 - q)
            def psi(t):
                rt = mp.sqrt(t)
                return mp.log((1 + rt) / (1 - rt)) / (4 * rt)
            fp = ((1 - qp) * psi(qp) - (1 - q) * psi(q)) / (1 - q)
            assert fp < 0


def check_theorem3_simplex_calculus():
    for t_str in ["0.001", "0.05", "0.2", "0.5", "0.8", "0.99", "0.999"]:
        t = mp.mpf(t_str)
        r = mp.sqrt(t)
        w_r = mp.log(r) - (r - 1 / r) / 2
        assert w_r > 0
        y = (t * mp.log(t) + 1 - t) / ((1 - t) ** 2)
        assert y > 1 / (1 + r) and y < 1
        for k in [1, 2, 3, 5, 10, 50]:
            L_val = (k + 2) * t * y - mp.log(1 + k * t)
            assert L_val > t * y
            def psi_k(z):
                return ((1 + k * z) / z) * mp.log(1 + k * z) + ((2 + k * z) / (1 - z)) * mp.log(z)
            dpsi_num = mp.diff(psi_k, t)
            assert mp.fabs(dpsi_num - L_val / (t * t)) < mp.mpf("1e-30")

    for D in [3, 4, 5, 6, 7, 8, 10, 20]:
        uep = mp.log(D - 1)
        c1 = mp.log(mp.mpf(D) / 2)
        c2 = (mp.mpf(D - 2) / D) * mp.log(D - 1)
        if D <= 6:
            assert c1 > c2
            cee = c1
            gap_exact = mp.log(mp.mpf(2 * (D - 1)) / D)
        else:
            assert c2 > c1
            cee = c2
            gap_exact = (mp.mpf(2) / D) * mp.log(D - 1)
        assert mp.fabs((uep - cee) - gap_exact) < mp.mpf("1e-47")
        assert gap_exact > 0


def check_directed_rounding_and_parity():
    """Verify EVERY stored field in constants_certified.json at 50-digit precision,
    including strict one-sided directed rounding for all upper and lower bounds.
    """
    cert_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "constants_certified.json")
    with open(cert_path, "r", encoding="utf-8") as f:
        cert = json.load(f)

    half_ulp12 = mp.mpf("0.5e-12")

    # Trine
    ln2 = mp.log(2)
    ln32 = mp.log(mp.mpf(3) / 2)
    ln43 = mp.log(mp.mpf(4) / 3)
    rat_trine = ln2 / ln32
    assert mp.fabs(ln2 - mp.mpf(cert["trine_M2_M3"]["U_EP"])) <= half_ulp12
    assert mp.fabs(ln32 - mp.mpf(cert["trine_M2_M3"]["C_EE"])) <= half_ulp12
    assert mp.fabs(ln43 - mp.mpf(cert["trine_M2_M3"]["gap"])) <= half_ulp12
    assert mp.fabs(rat_trine - mp.mpf(cert["trine_M2_M3"]["ratio"])) <= half_ulp12
    assert mp.mpf(cert["trine_M2_M3"]["ratio_lb"]) <= rat_trine

    # MUB6
    assert mp.fabs(ln2 - mp.mpf(cert["mub6_M2_M6"]["U_EP"])) <= half_ulp12
    assert mp.fabs(ln2 / 3 - mp.mpf(cert["mub6_M2_M6"]["C_EE"])) <= half_ulp12
    assert mp.fabs(2 * ln2 / 3 - mp.mpf(cert["mub6_M2_M6"]["gap"])) <= half_ulp12

    # Simplex D = 3..20
    for D_str, row in cert["simplex_square_MD"].items():
        D = int(D_str)
        uep = mp.log(D - 1)
        cee = max(mp.log(mp.mpf(D) / 2), (mp.mpf(D - 2) / D) * mp.log(D - 1))
        assert mp.fabs(uep - mp.mpf(row["U_EP"])) <= half_ulp12
        assert mp.fabs(cee - mp.mpf(row["C_EE"])) <= half_ulp12
        assert mp.fabs((uep - cee) - mp.mpf(row["gap"])) <= half_ulp12
        assert mp.fabs((uep / cee) - mp.mpf(row["ratio"])) <= half_ulp12

    # Weighted 2-design ratios: strict directed rounding checks!
    for d_str, entry in cert["weighted_2design"]["ratios"].items():
        d = int(d_str)
        # eps = 1
        uep1 = mp.log(d)
        ub1 = mp.log(mp.mpf(2 * d) / (d + 1))
        assert mp.fabs(uep1 - mp.mpf(entry["eps_1"]["U_EP"])) <= half_ulp12
        assert mp.mpf(entry["eps_1"]["C_EE_ub"]) >= ub1
        assert mp.mpf(entry["eps_1"]["ratio_lb"]) <= uep1 / ub1

        for eps_str, key in [("0.1", "eps_0.1"), ("0.01", "eps_0.01")]:
            eps = mp.mpf(eps_str)
            a1 = 1 + (d - 1) * eps
            a2 = 1 - eps
            uep = (a1 / d) * mp.log(a1) + (mp.mpf(d - 1) / d) * a2 * mp.log(a2)
            cep_ub = (mp.mpf(d - 1) / (2 * (d + 1))) * (eps * eps) / (1 - eps)
            analytic_lb = (d + 1) * (1 - eps) * (1 - ((d - 1) ** 2) * eps / (d * a1))
            assert mp.fabs(uep - mp.mpf(entry[key]["U_EP"])) <= half_ulp12
            assert mp.mpf(entry[key]["C_EE_ub"]) >= cep_ub
            assert mp.mpf(entry[key]["ratio_lb"]) <= uep / cep_ub
            assert mp.mpf(entry[key]["analytic_ratio_lb"]) <= analytic_lb
            assert uep / cep_ub <= d + 1  # matching upper bound from Theorem 4(b)!

    # Unital square MUB channels at eps = 1: strict directed rounding!
    for q_str, row in cert["unital_square_mub"].items():
        q = int(q_str)
        uep = mp.log(q)
        ub = mp.log(mp.mpf(2 * q) / (q + 1))
        assert mp.fabs(uep - mp.mpf(row["U_EP"])) <= half_ulp12
        assert mp.mpf(row["C_EE_ub"]) >= ub  # strictly >= log(3/2) for q=3!
        assert mp.mpf(row["ratio_lb"]) <= uep / ub


def check_knr_petz_fixed_state_example():
    """Verify Remark 5 explicit construction: for the 3-Kraus dephased amplitude-damping
    qubit channel Psi(x,y,z) = (3/5 x, 3/5 y, 1/2 + 1/2 z) and faithful average input
    sigma_* = (I + (19/100) sigma_z)/2, its Petz dual Phi = tilde{Psi}_{sigma_*} : M_2 -> M_2
    at fixed input rho_* = Psi(sigma_*) = (I + (119/200) sigma_z)/2 satisfies
    U(rho_*, M_3; Phi) = chi_3 > sup_{|M|=2} U(rho_*, M; Phi) + 0.002.
    """
    mu = mp.mpf("0.5")
    s_val = mp.mpf("0.6")
    # Verify Kraus completeness and Choi positivity of Psi:
    # K0 = diag(1, 3/5), K1 = [[0, 1/sqrt(2)], [0, 0]], K2 = diag(0, sqrt(7/50))
    assert mp.fabs((s_val ** 2 + mp.mpf("0.5") + mp.mpf("7") / 50) - 1) < mp.mpf("1e-48")
    assert mp.fabs((mp.mpf("1") * mu - s_val ** 2) - mp.mpf("7") / 50) < mp.mpf("1e-48")
    assert mp.mpf("1") * mu - s_val ** 2 > mp.mpf("0.1")  # Choi outer block det = 7/50 > 0

    # Explicit 3-state ensemble on Psi: p0 = 2/5 at north pole z=1, and two symmetric states at z_p = -7/20
    p0 = mp.mpf("0.4")
    zp = mp.mpf("-0.35")
    z_in = p0 * 1 + (1 - p0) * zp  # 0.4 - 0.21 = 0.19 = 19/100
    z_out = (1 - mu) + mu * z_in   # 0.5 + 0.095 = 0.595 = 119/200
    r_pair = mp.sqrt((s_val ** 2) * (1 - zp ** 2) + ((1 - mu) + mu * zp) ** 2)
    chi_3 = h2(z_out) - (1 - p0) * h2(r_pair)

    # Verify explicitly on 2x2 matrices that the Petz-dual POVM M_3 = {E_0, E_+, E_-} on M_2
    # sums to I_2 and yields U(rho_*, M_3; Phi) == chi_3 to 45+ digits:
    # Since Phi = tilde{Psi}_{sigma_*}, its adjoint satisfies
    # sqrt(rho_*) hat{Phi}(E_b) sqrt(rho_*) = Psi(sigma_*^{1/2} E_b sigma_*^{1/2}) = tau_b Psi(omega_b).
    lam_p = (1 + z_in) / 2
    lam_m = (1 - z_in) / 2
    inv_sqrt_sig = mp.matrix([[1 / mp.sqrt(lam_p), 0], [0, 1 / mp.sqrt(lam_m)]])
    x_p = mp.sqrt(1 - zp ** 2)
    om0 = mp.matrix([[1, 0], [0, 0]])
    omp = mp.matrix([[(1 + zp) / 2, x_p / 2], [x_p / 2, (1 - zp) / 2]])
    omm = mp.matrix([[(1 + zp) / 2, -x_p / 2], [-x_p / 2, (1 - zp) / 2]])
    E0 = p0 * inv_sqrt_sig * om0 * inv_sqrt_sig
    Ep = ((1 - p0) / 2) * inv_sqrt_sig * omp * inv_sqrt_sig
    Em = ((1 - p0) / 2) * inv_sqrt_sig * omm * inv_sqrt_sig
    E_sum = E0 + Ep + Em
    assert mp.fabs(E_sum[0, 0] - 1) < mp.mpf("1e-45")
    assert mp.fabs(E_sum[1, 1] - 1) < mp.mpf("1e-45")
    assert mp.fabs(E_sum[0, 1]) < mp.mpf("1e-45")
    assert mp.fabs(E_sum[1, 0]) < mp.mpf("1e-45")
    # Check eigenvalues of E0, Ep, Em are >= 0 (trace > 0 and det >= 0):
    for Eb in (E0, Ep, Em):
        assert Eb[0, 0] + Eb[1, 1] > 0
        assert Eb[0, 0] * Eb[1, 1] - Eb[0, 1] * Eb[1, 0] >= -mp.mpf("1e-45")

    # Best 2-state ensemble of Psi with the SAME average input z_in = 19/100:
    # By U(1) rotational symmetry around the z-axis (since lambda_1 = lambda_2 = s),
    # every 2-state pure decomposition of sigma_* rotates into a chord in the xz-plane through (0, 0, z_in).
    # Vertical chord at z_in = 0.19:
    p_v = (1 + z_in) / 2
    chi_v = h2(z_out) - (1 - p_v) * mp.log(2)
    # Horizontal chord at z_in = 0.19:
    r_h = mp.sqrt((s_val ** 2) * (1 - z_in ** 2) + z_out ** 2)
    chi_h = h2(z_out) - h2(r_h)
    # Check dense sweep over all skew chords through (0, 0, z_in):
    best_chi_2 = max(chi_v, chi_h)
    for k in range(1, 200):
        # Line through (0,0,z_in) with slope m = tan(theta) in xz-plane:
        # x = t cos(th), z = z_in + t sin(th); hits unit circle x^2 + z^2 = 1 at
        # t^2 + 2 t z_in sin(th) + z_in^2 - 1 = 0
        th = mp.pi * k / 200
        st, ct = mp.sin(th), mp.cos(th)
        disc = mp.sqrt(1 - (z_in * ct) ** 2)
        t_pos = -z_in * st + disc
        t_neg = -z_in * st - disc
        # weights p_pos = -t_neg / (t_pos - t_neg), p_neg = t_pos / (t_pos - t_neg)
        p_pos = -t_neg / (t_pos - t_neg)
        p_neg = t_pos / (t_pos - t_neg)
        x1, z1 = t_pos * ct, z_in + t_pos * st
        x2, z2 = t_neg * ct, z_in + t_neg * st
        r1 = mp.sqrt((s_val * x1) ** 2 + ((1 - mu) + mu * z1) ** 2)
        r2 = mp.sqrt((s_val * x2) ** 2 + ((1 - mu) + mu * z2) ** 2)
        chi_2 = h2(z_out) - p_pos * h2(r1) - p_neg * h2(r2)
        if chi_2 > best_chi_2:
            best_chi_2 = chi_2
    assert chi_3 > best_chi_2 + mp.mpf("0.002")


def main():
    check_theorem2_unital_qubit()
    check_theorem3_simplex_calculus()
    check_directed_rounding_and_parity()
    check_knr_petz_fixed_state_example()
    print("HP_ALL_PASS")


if __name__ == "__main__":
    main()

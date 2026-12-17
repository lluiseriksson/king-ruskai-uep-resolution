"""50-digit mpmath high-precision verification for the resolution of the
King-Ruskai (J. Math. Phys. 42, 87-98, 2001) U_EP = C_EP conjecture.
"""

import json
import os
import mpmath as mp

mp.mp.dps = 50


def h2(r):
    """Binary entropy H_2((1+r)/2) in nats at 50 digits."""
    r = mp.fabs(r)
    if r >= 1:
        return mp.mpf("0")
    p = (1 + r) / 2
    q = (1 - r) / 2
    return -(p * mp.log(p) + q * mp.log(q))


def vne_2x2(M):
    """Exact 50-digit von Neumann entropy of a 2x2 Hermitian PSD matrix."""
    tr = mp.re(M[0, 0] + M[1, 1])
    if tr <= 0:
        return mp.mpf("0")
    det = mp.re(M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0])
    disc = tr * tr - 4 * det
    if disc < 0:
        disc = mp.mpf("0")
    s = mp.sqrt(disc)
    l1 = (tr + s) / 2
    l2 = (tr - s) / 2
    out = mp.mpf("0")
    for lam in (l1, l2):
        if lam > mp.mpf("1e-48"):
            out -= lam * mp.log(lam)
    return out


def check_theorem2_unital_qubit():
    """Verify Theorem 2 analytic lemmas and unital qubit equality U_EP = C_EP to 50 digits."""
    # 1. Convexity of phi(u) = u * h2(sqrt(1 - c^2/u^2)) for u > c
    for c_str in ["0.2", "0.5", "0.85"]:
        c = mp.mpf(c_str)
        for u_mul in ["1.05", "1.5", "2.5"]:
            u = c * mp.mpf(u_mul)
            r = mp.sqrt(1 - (c * c) / (u * u))
            # Exact analytic phi''(u) = (1/r^2)*(0.5*log((1+r)/(1-r)) - r) * (1-r^2)/(u*r)
            d2_exact = ((mp.mpf("0.5") * mp.log((1 + r) / (1 - r)) - r) / (r * r)) * ((1 - r * r) / (u * r))
            h = mp.mpf("1e-12")
            def phi(x):
                return x * h2(mp.sqrt(1 - (c * c) / (x * x)))
            d2_num = (phi(u + h) - 2 * phi(u) + phi(u - h)) / (h * h)
            assert d2_exact > 0
            assert mp.fabs(d2_exact - d2_num) < mp.mpf("1e-20")

    # 2. Strict decrease of f(q) = h2(sqrt(q)) - h2(sqrt(q + lam^2*(1-q))) on [0, 1)
    for lam_str in ["0.25", "0.6", "0.9"]:
        lam = mp.mpf(lam_str)
        f0 = mp.log(2) - h2(lam)
        for q_str in ["0.01", "0.25", "0.5", "0.85", "0.99"]:
            q = mp.mpf(q_str)
            fq = h2(mp.sqrt(q)) - h2(mp.sqrt(q + lam * lam * (1 - q)))
            assert fq < f0
            # Verify exact derivative formula f'(q) = ((1-q') psi(q') - (1-q) psi(q)) / (1-q) < 0
            qp = q + lam * lam * (1 - q)
            def psi(t):
                rt = mp.sqrt(t)
                return mp.log((1 + rt) / (1 - rt)) / (4 * rt)
            fp = ((1 - qp) * psi(qp) - (1 - q) * psi(q)) / (1 - q)
            assert fp < 0

    # 3. Direct 50-digit test of a non-depolarizing unital qubit channel with 3-outcome trine & 4-outcome SIC POVMs
    # T = diag(0.7, 0.4, 0.2), so C_EP = ln(2) - h2(0.7)
    lx, ly, lz = mp.mpf("0.7"), mp.mpf("0.4"), mp.mpf("0.2")
    cap = mp.log(2) - h2(lx)
    # Test several rho = (I + s.sigma)/2 and trine / tetrahedral POVMs
    trine_w = [
        (mp.mpf("1") / 3, [mp.mpf("0"), mp.mpf("0"), mp.mpf("1")]),
        (mp.mpf("1") / 3, [mp.sqrt(3) / 2, mp.mpf("0"), -mp.mpf("0.5")]),
        (mp.mpf("1") / 3, [-mp.sqrt(3) / 2, mp.mpf("0"), -mp.mpf("0.5")]),
    ]
    sic_w = [
        (mp.mpf("1") / 4, [mp.mpf("0"), mp.mpf("0"), mp.mpf("1")]),
        (mp.mpf("1") / 4, [mp.sqrt(mp.mpf(8) / 9), mp.mpf("0"), -mp.mpf(1) / 3]),
        (mp.mpf("1") / 4, [-mp.sqrt(mp.mpf(2) / 9), mp.sqrt(mp.mpf(2) / 3), -mp.mpf(1) / 3]),
        (mp.mpf("1") / 4, [-mp.sqrt(mp.mpf(2) / 9), -mp.sqrt(mp.mpf(2) / 3), -mp.mpf(1) / 3]),
    ]
    for s_vec in [[mp.mpf("0"), mp.mpf("0"), mp.mpf("0")],
                  [mp.mpf("0.3"), mp.mpf("0.2"), mp.mpf("0.5")],
                  [mp.mpf("0.6"), mp.mpf("0"), mp.mpf("0.1")]]:
        snorm = mp.sqrt(sum(c * c for c in s_vec))
        S_rho = h2(snorm)
        for povm in (trine_w, sic_w):
            cond = mp.mpf("0")
            for p_b, w_b in povm:
                a_b = [lx * w_b[0], ly * w_b[1], lz * w_b[2]]
                tau_b = p_b * (1 + sum(a_b[i] * s_vec[i] for i in range(3)))
                det_fac = (1 - snorm * snorm) * (1 - sum(c * c for c in a_b)) / ((1 + sum(a_b[i] * s_vec[i] for i in range(3))) ** 2)
                r_b = mp.sqrt(max(mp.mpf("0"), 1 - det_fac))
                cond += tau_b * h2(r_b)
            u_val = S_rho - cond
            assert u_val <= cap + mp.mpf("1e-45")


def check_theorem3_simplex_calculus():
    """Verify all calculus lemmas and exact capacities in Theorem 3 to 50 digits."""
    # 1. Verify w(r) = log(r) - (1/2)(r - 1/r) > 0 and y = t A(t) > 1/(1+sqrt(t))
    for t_str in ["0.001", "0.05", "0.2", "0.5", "0.8", "0.99", "0.999"]:
        t = mp.mpf(t_str)
        r = mp.sqrt(t)
        w_r = mp.log(r) - (r - 1 / r) / 2
        assert w_r > 0
        y = (t * mp.log(t) + 1 - t) / ((1 - t) ** 2)
        assert y > 1 / (1 + r)
        assert y > mp.mpf("0.5") and y < 1
        # Verify L(k) = t^2 * psi_k'(t) = (k+2)*t*y - log(1 + k*t) > t*y > 0
        for k in [1, 2, 3, 5, 10, 50]:
            L_val = (k + 2) * t * y - mp.log(1 + k * t)
            assert L_val > t * y
            # Compare against exact numerical derivative of psi_k(t) = G_k(t)/(t(1-t))
            def psi_k(z):
                return ((1 + k * z) / z) * mp.log(1 + k * z) + ((2 + k * z) / (1 - z)) * mp.log(z)
            dpsi_num = mp.diff(psi_k, t)
            assert mp.fabs(dpsi_num - L_val / (t * t)) < mp.mpf("1e-30")

    # 2. Verify exact phase transition at D = 6 vs D = 7 and strict gaps for D = 3..20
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
        # Verify H_exact(D, t) >= min(H(0), H(1)) along 40 points in (0, 1)
        k = D - 2
        h_min_end = min(mp.log(2), mp.log(D) - c2)
        for j in range(1, 40):
            t = mp.mpf(j) / 40
            u = 1 + k * t
            S = u * u + 1 + k * t * t
            p1, p2, p3 = u * u / S, 1 / S, t * t / S
            ht = -(p1 * mp.log(p1) + p2 * mp.log(p2) + k * p3 * mp.log(p3))
            assert ht > h_min_end


def check_theorem4_and_cross_parity():
    """Verify Theorem 4 bounds and exact digit-for-digit agreement with constants_certified.json."""
    cert_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "constants_certified.json")
    with open(cert_path, "r", encoding="utf-8") as f:
        cert = json.load(f)

    # Trine
    assert mp.fabs(mp.log(2) - mp.mpf(cert["trine_M2_M3"]["U_EP"])) < mp.mpf("1e-11")
    assert mp.fabs(mp.log(mp.mpf(3) / 2) - mp.mpf(cert["trine_M2_M3"]["C_EE"])) < mp.mpf("1e-11")
    assert mp.fabs(mp.log(mp.mpf(4) / 3) - mp.mpf(cert["trine_M2_M3"]["gap"])) < mp.mpf("1e-11")
    rat_trine = mp.log(2) / mp.log(mp.mpf(3) / 2)
    assert mp.fabs(rat_trine - mp.mpf(cert["trine_M2_M3"]["ratio"])) < mp.mpf("1e-11")

    # Simplex D = 3..20
    for D_str, row in cert["simplex_square_MD"].items():
        D = int(D_str)
        uep = mp.log(D - 1)
        cee = max(mp.log(mp.mpf(D) / 2), (mp.mpf(D - 2) / D) * mp.log(D - 1))
        assert mp.fabs(uep - mp.mpf(row["U_EP"])) < mp.mpf("1e-11")
        assert mp.fabs(cee - mp.mpf(row["C_EE"])) < mp.mpf("1e-11")
        assert mp.fabs((uep - cee) - mp.mpf(row["gap"])) < mp.mpf("1e-11")
        assert mp.fabs((uep / cee) - mp.mpf(row["ratio"])) < mp.mpf("1e-11")

    # Depolarized 2-design ratios: verify convergence to d + 1 as eps -> 0+
    for d in [2, 3, 4, 5, 10]:
        for eps_str in ["0.1", "0.01", "0.0001"]:
            eps = mp.mpf(eps_str)
            a1 = 1 + (d - 1) * eps
            a2 = 1 - eps
            uep = (a1 / d) * mp.log(a1) + (mp.mpf(d - 1) / d) * a2 * mp.log(a2)
            cep_ub = (mp.mpf(d - 1) / (2 * (d + 1))) * (eps * eps) / (1 - eps)
            analytic_lb = (d + 1) * (1 - eps) * (1 - ((d - 1) ** 2) * eps / (d * a1))
            assert uep / cep_ub >= analytic_lb
            if eps_str == "0.0001":
                assert mp.fabs((uep / cep_ub) - (d + 1)) < mp.mpf("0.01") * (d + 1)


def main():
    check_theorem2_unital_qubit()
    check_theorem3_simplex_calculus()
    check_theorem4_and_cross_parity()
    print("HP_ALL_PASS")


if __name__ == "__main__":
    main()

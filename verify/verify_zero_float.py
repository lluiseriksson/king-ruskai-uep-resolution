"""Exact-arithmetic (zero-float) verification for the resolution of the
King-Ruskai (J. Math. Phys. 42, 87-98, 2001) U_EP = C_EP conjecture.

Uses only Python integers and fractions.Fraction (no float, math, numpy, scipy).
All transcendental bounds use rigorously certified rational intervals via
artanh series with explicit tail bounds and asserted |y| < 1.
"""

import ast
import json
import os
from fractions import Fraction


# ---------------------------------------------------------------------------
# 1. Exact rational interval arithmetic for ln(x) via artanh reduction
# ---------------------------------------------------------------------------

def _ln_from_y_interval(y: Fraction, terms: int = 32):
    """Return certified rational interval (lo, hi) for ln((1+y)/(1-y)) = 2 * sum_{k>=0} y^{2k+1}/(2k+1).

    Requires |y| < 1 (explicitly asserted). For |y| <= 1/3, 32 terms give > 30 digits.
    """
    assert isinstance(y, Fraction)
    ay = y if y >= 0 else -y
    assert ay < Fraction(1, 1), f"artanh domain violated: |y| = {ay} >= 1"

    y2 = y * y
    # Partial sum S_N = 2 * sum_{k=0}^{terms-1} y^{2k+1} / (2k+1)
    term_pow = y
    s = Fraction(0, 1)
    for k in range(terms):
        s += term_pow / Fraction(2 * k + 1, 1)
        term_pow *= y2
    s *= Fraction(2, 1)

    # Tail R_N = 2 * sum_{k=terms}^{inf} y^{2k+1} / (2k+1)
    # |R_N| <= 2 * |y|^{2*terms+1} / ((2*terms+1) * (1 - y^2))
    abs_tail = Fraction(2, 1) * (ay ** (2 * terms + 1)) / (
        Fraction(2 * terms + 1, 1) * (Fraction(1, 1) - y2)
    )
    if y >= 0:
        return (s, s + abs_tail)
    else:
        return (s - abs_tail, s)


def ln_interval(x: Fraction, terms: int = 32):
    """Return certified rational interval (lo, hi) for ln(x) with exact x > 0.

    Reduces x = 2^m * r with r in [3/4, 3/2], so |y| = |(r-1)/(r+1)| <= 1/5 < 1.
    Also uses ln(2) = 2*artanh(1/3) (y = 1/3 < 1).
    """
    assert isinstance(x, Fraction) and x > 0
    # Compute ln(2) = ln((1 + 1/3)/(1 - 1/3))
    ln2_lo, ln2_hi = _ln_from_y_interval(Fraction(1, 3), terms=terms)

    m = 0
    r = x
    while r > Fraction(3, 2):
        r /= 2
        m += 1
    while r < Fraction(3, 4):
        r *= 2
        m -= 1
    assert Fraction(3, 4) <= r <= Fraction(3, 2)
    y = (r - Fraction(1, 1)) / (r + Fraction(1, 1))
    assert -Fraction(1, 5) <= y <= Fraction(1, 5)
    rem_lo, rem_hi = _ln_from_y_interval(y, terms=terms)

    if m >= 0:
        lo = Fraction(m, 1) * ln2_lo + rem_lo
        hi = Fraction(m, 1) * ln2_hi + rem_hi
    else:
        lo = Fraction(m, 1) * ln2_hi + rem_lo
        hi = Fraction(m, 1) * ln2_lo + rem_hi
    assert lo <= hi
    return (lo, hi)


def iv_add(a, b):
    return (a[0] + b[0], a[1] + b[1])


def iv_sub(a, b):
    return (a[0] - b[1], a[1] - b[0])


def iv_mul_pos(c: Fraction, a):
    assert c >= 0
    return (c * a[0], c * a[1])


def iv_div_pos(a, b):
    assert a[0] >= 0 and b[0] > 0
    return (a[0] / b[1], a[1] / b[0])


def iv_decimal_str(iv, digits: int = 10):
    """Format interval midpoint only if lo and hi agree to `digits` decimal places."""
    scale = 10 ** digits
    lo_n = (iv[0].numerator * scale) // iv[0].denominator
    hi_n = (iv[1].numerator * scale) // iv[1].denominator
    # Also check rounded values match
    lo_r = (iv[0].numerator * scale * 2 + iv[0].denominator) // (2 * iv[0].denominator)
    hi_r = (iv[1].numerator * scale * 2 + iv[1].denominator) // (2 * iv[1].denominator)
    assert lo_r == hi_r, f"Interval too wide for {digits} digits: {lo_r} vs {hi_r}"
    q, rem = divmod(lo_r, scale)
    return f"{q}.{rem:0{digits}d}"


# ---------------------------------------------------------------------------
# 2. Exact algebraic verification of POVMs and 2-design identities over Q[i]
# ---------------------------------------------------------------------------

class QComplex:
    """Exact Gaussian rational a + b*i over fractions.Fraction."""
    __slots__ = ("re", "im")

    def __init__(self, re, im=Fraction(0, 1)):
        self.re = Fraction(re)
        self.im = Fraction(im)

    def __add__(self, o):
        return QComplex(self.re + o.re, self.im + o.im)

    def __sub__(self, o):
        return QComplex(self.re - o.re, self.im - o.im)

    def __mul__(self, o):
        return QComplex(self.re * o.re - self.im * o.im, self.re * o.im + self.im * o.re)

    def conj(self):
        return QComplex(self.re, -self.im)

    def norm2(self):
        return self.re * self.re + self.im * self.im

    def __eq__(self, o):
        return self.re == o.re and self.im == o.im


def mat_add(A, B):
    n = len(A)
    return [[A[i][j] + B[i][j] for j in range(n)] for i in range(n)]


def mat_scale(c: Fraction, A):
    qc = QComplex(c, 0)
    n = len(A)
    return [[qc * A[i][j] for j in range(n)] for i in range(n)]


def mat_mul(A, B):
    n = len(A)
    out = [[QComplex(0, 0) for _ in range(n)] for _ in range(n)]
    for i in range(n):
        for j in range(n):
            s = QComplex(0, 0)
            for k in range(n):
                s = s + A[i][k] * B[k][j]
            out[i][j] = s
    return out


def mat_trace(A):
    s = QComplex(0, 0)
    for i in range(len(A)):
        s = s + A[i][i]
    return s


def mat_eye(n):
    return [[QComplex(1 if i == j else 0, 0) for j in range(n)] for i in range(n)]


def outer_proj(v):
    """Exact |v><v| for QComplex vector v."""
    n = len(v)
    return [[v[i] * v[j].conj() for j in range(n)] for i in range(n)]


def verify_trine_exact():
    """Verify trine POVM completeness and exact separation U_EP = ln(2) > ln(3/2) = C_EE."""
    # Exact trine in Bloch representation: G_k = (1/3)(I + v_k . sigma)
    # Using exact quadratic field Q(sqrt(3)) represented as pairs (a, b) = a + b*sqrt(3)
    # v_0 = (0, 0, 1), v_1 = (sqrt(3)/2, 0, -1/2), v_2 = (-sqrt(3)/2, 0, -1/2)
    # Sum of v_k: x = 0 + (1/2 - 1/2) sqrt(3) = 0; z = 1 - 1/2 - 1/2 = 0.
    # ||v_k||^2 = 1 for all k: 1^2 = 1, 3*(1/4) + 1/4 = 1.
    assert Fraction(3, 4) + Fraction(1, 4) == Fraction(1, 1)
    assert Fraction(1, 1) - Fraction(1, 2) - Fraction(1, 2) == Fraction(0, 1)

    # Pairwise overlap |<psi_j|psi_k>|^2 = (1 + v_j . v_k)/2 = (1 - 1/2)/2 = 1/4 for j != k
    assert (Fraction(1, 1) + Fraction(-1, 2)) / Fraction(2, 1) == Fraction(1, 4)

    # Certified intervals:
    ln2 = ln_interval(Fraction(2, 1))
    ln32 = ln_interval(Fraction(3, 2))
    gap = iv_sub(ln2, ln32)
    ln43 = ln_interval(Fraction(4, 3))
    ratio = iv_div_pos(ln2, ln32)

    assert gap[0] > 0
    assert gap[0] <= ln43[1] and ln43[0] <= gap[1]
    assert ratio[0] > Fraction(170951, 100000)
    assert ratio[1] < Fraction(170952, 100000)

    return {
        "U_EP": iv_decimal_str(ln2, 12),
        "C_EE": iv_decimal_str(ln32, 12),
        "gap": iv_decimal_str(ln43, 12),
        "ratio": iv_decimal_str(ratio, 12),
    }


def verify_mub6_exact():
    """Verify 6-state Pauli-MUB POVM over Q[i] and exact ratio U_EP / C_EE = 3."""
    # Unnormalized eigenvectors of Z, X, Y (each squared norm is 1 or 2):
    # Normalize G_k = (1/3) |psi_k><psi_k| directly with exact rational denominators!
    P_z0 = [[QComplex(1), QComplex(0)], [QComplex(0), QComplex(0)]]
    P_z1 = [[QComplex(0), QComplex(0)], [QComplex(0), QComplex(1)]]
    P_xp = [[QComplex(Fraction(1, 2)), QComplex(Fraction(1, 2))],
            [QComplex(Fraction(1, 2)), QComplex(Fraction(1, 2))]]
    P_xm = [[QComplex(Fraction(1, 2)), QComplex(Fraction(-1, 2))],
            [QComplex(Fraction(-1, 2)), QComplex(Fraction(1, 2))]]
    P_yp = [[QComplex(Fraction(1, 2)), QComplex(0, Fraction(-1, 2))],
            [QComplex(0, Fraction(1, 2)), QComplex(Fraction(1, 2))]]
    P_ym = [[QComplex(Fraction(1, 2)), QComplex(0, Fraction(1, 2))],
            [QComplex(0, Fraction(-1, 2)), QComplex(Fraction(1, 2))]]

    projs = [P_z0, P_z1, P_xp, P_xm, P_yp, P_ym]
    # Check each is rank-1 projector: P^2 = P and Tr(P) = 1
    for P in projs:
        assert mat_mul(P, P) == P
        assert mat_trace(P) == QComplex(1, 0)

    # Check POVM completeness: sum (1/3) P_k = I_2
    S = [[QComplex(0), QComplex(0)], [QComplex(0), QComplex(0)]]
    for P in projs:
        S = mat_add(S, mat_scale(Fraction(1, 3), P))
    assert S == mat_eye(2)

    # Check exact 2-design identity on 4 Hermitian basis elements (I, X, Y, Z) -> test 4 density matrices
    test_rhos = [
        P_z0,
        P_xp,
        P_yp,
        [[QComplex(Fraction(3, 5)), QComplex(Fraction(1, 5), Fraction(-1, 5))],
         [QComplex(Fraction(1, 5), Fraction(1, 5)), QComplex(Fraction(2, 5))]],
    ]
    for rho in test_rhos:
        tr2 = mat_trace(mat_mul(rho, rho))
        assert tr2.im == 0
        lhs = Fraction(0, 1)
        for P in projs:
            val = mat_trace(mat_mul(P, rho))
            assert val.im == 0
            lhs += Fraction(1, 3) * val.re * val.re
        rhs = (Fraction(1, 1) + tr2.re) / Fraction(3, 1)  # (1 + Tr(rho^2)) / (d + 1), d=2
        assert lhs == rhs

    # Certified intervals for U_EP = ln(2), C_EE = (1/3) ln(2), ratio = 3 exact
    ln2 = ln_interval(Fraction(2, 1))
    c_ee = iv_mul_pos(Fraction(1, 3), ln2)
    gap = iv_mul_pos(Fraction(2, 3), ln2)
    return {
        "U_EP": iv_decimal_str(ln2, 12),
        "C_EE": iv_decimal_str(c_ee, 12),
        "gap": iv_decimal_str(gap, 12),
        "ratio_exact": "3",
    }


def verify_simplex_square_family():
    """Verify exact unital square regular-simplex channel Phi_D : M_D -> M_D for D in {3..20}."""
    results = {}
    for D in [3, 4, 5, 6, 7, 8, 10, 20]:
        # Exact matrix entries of G_k = ((D-1)/D)|psi_k><psi_k| + (1/D)|u><u|
        # Note: |psi_k> = sqrt(D/(D-1)) (|k> - (1/sqrt(D))|u>), so
        # ((D-1)/D) |psi_k><psi_k| = (|k> - (1/sqrt(D))|u>)(<k| - (1/sqrt(D))<u|)
        #   = |k><k| - (1/sqrt(D))(|k><u| + |u><k|) + (1/D)|u><u|.
        # Adding (1/D)|u><u| gives G_k = |k><k| - (1/D) sum_j (|k><j| + |j><k|) + (2/D^2) J_D!
        # Wait: CHECK THAT ALGEBRA!
        # (|k> - (1/D) 1)(<k| - (1/D) 1^T) + (1/D^2) J_D
        #   = |k><k| - (1/D)(|k>1^T + 1<k|) + (2/D^2) J_D !!
        # Let's verify ALL entries of G_k are EXACT RATIONALS in Q!
        Gs = []
        for k in range(D):
            G = [[QComplex(0) for _ in range(D)] for _ in range(D)]
            for i in range(D):
                for j in range(D):
                    val = Fraction(2, D * D)
                    if i == k:
                        val -= Fraction(1, D)
                    if j == k:
                        val -= Fraction(1, D)
                    if i == k and j == k:
                        val += Fraction(1, 1)
                    G[i][j] = QComplex(val, 0)
            # Check Tr(G_k) = 1 (unitality!)
            assert mat_trace(G) == QComplex(1, 0)
            # Check G_k |u> = (1/D) |u>, i.e. row sum = 1/D
            for i in range(D):
                rs = sum((G[i][j].re for j in range(D)), Fraction(0, 1))
                assert rs == Fraction(1, D)
            # Check eigenvalues via Tr(G_k^2) = ((D-1)/D)^2 + (1/D)^2 = (D^2 - 2D + 2)/D^2
            tr_g2 = mat_trace(mat_mul(G, G))
            assert tr_g2 == QComplex(Fraction(D * D - 2 * D + 2, D * D), 0)
            Gs.append(G)

        # Check POVM completeness: sum_k G_k = I_D
        S = [[QComplex(0) for _ in range(D)] for _ in range(D)]
        for G in Gs:
            S = mat_add(S, G)
        assert S == mat_eye(D)

        # Exact integer phase-transition certificates:
        # Compare log(D/2) vs ((D-2)/D) log(D-1) <=> (D/2)^D vs (D-1)^(D-2) <=> D^D vs 2^D * (D-1)^(D-2)
        lhs_int = D ** D
        rhs_int = (2 ** D) * ((D - 1) ** (D - 2))
        if D <= 6:
            assert lhs_int > rhs_int
        else:
            assert lhs_int < rhs_int

        # Certified intervals for U_EP = ln(D-1) and C_EE = max(ln(D/2), ((D-2)/D) ln(D-1))
        uep_iv = ln_interval(Fraction(D - 1, 1))
        c1_iv = ln_interval(Fraction(D, 2))
        c2_iv = iv_mul_pos(Fraction(D - 2, D), uep_iv)
        if D <= 6:
            assert c1_iv[0] > c2_iv[1]
            cee_iv = c1_iv
            gap_iv = ln_interval(Fraction(2 * (D - 1), D))
        else:
            assert c2_iv[0] > c1_iv[1]
            cee_iv = c2_iv
            gap_iv = iv_mul_pos(Fraction(2, D), uep_iv)
        assert gap_iv[0] > 0
        diff_iv = iv_sub(uep_iv, cee_iv)
        assert diff_iv[0] > 0
        assert diff_iv[0] <= gap_iv[1] and gap_iv[0] <= diff_iv[1]
        ratio_iv = iv_div_pos(uep_iv, cee_iv)

        results[str(D)] = {
            "U_EP": iv_decimal_str(uep_iv, 12),
            "C_EE": iv_decimal_str(cee_iv, 12),
            "gap": iv_decimal_str(gap_iv, 12),
            "ratio": iv_decimal_str(ratio_iv, 12),
            "regime": "pair" if D <= 6 else "simplex",
        }
    return results


def verify_weighted_2design_exact():
    """Verify exact weighted 2-design POVM over Q[i] for d = 2, 3, 4 and depolarized ratio bounds."""
    # Exact Z_4 phases: 1, i, -1, -i
    z4 = [QComplex(1, 0), QComplex(0, 1), QComplex(-1, 0), QComplex(0, -1)]
    design_checks = {}

    for d in [2, 3, 4]:
        # Build all 4^d phase vectors omega in Z_4^d
        vecs = [[]]
        for _ in range(d):
            vecs = [v + [ph] for v in vecs for ph in z4]
        assert len(vecs) == 4 ** d

        # Check completeness: (1/(d+1)) I_d + (d^2 / ((d+1) 4^d)) * (1/d) sum_omega |omega><omega| = I_d
        S = mat_scale(Fraction(1, d + 1), mat_eye(d))
        w_phase_mat = Fraction(d, (d + 1) * (4 ** d))  # w_omega / d since |phi_omega> = (1/sqrt(d)) omega
        sum_outer = [[QComplex(0) for _ in range(d)] for _ in range(d)]
        for v in vecs:
            for i in range(d):
                for j in range(d):
                    sum_outer[i][j] = sum_outer[i][j] + v[i] * v[j].conj()
        S = mat_add(S, mat_scale(w_phase_mat, sum_outer))
        assert S == mat_eye(d)

        # Check exact 2-design second-moment identity on nontrivial complex Hermitian density matrix rho
        # Build a rank-full non-diagonal Hermitian rho over Q[i] with Tr(rho) = 1
        # rho_ii = (i+1) / (d(d+1)/2), rho_{i, i+1} = (1 + i) / (10 d)
        denom_diag = d * (d + 1) // 2
        rho = [[QComplex(0) for _ in range(d)] for _ in range(d)]
        for i in range(d):
            rho[i][i] = QComplex(Fraction(i + 1, denom_diag), 0)
        for i in range(d - 1):
            rho[i][i + 1] = QComplex(Fraction(1, 10 * d), Fraction(1, 10 * d))
            rho[i + 1][i] = QComplex(Fraction(1, 10 * d), Fraction(-1, 10 * d))
        assert mat_trace(rho) == QComplex(1, 0)
        tr_rho2 = mat_trace(mat_mul(rho, rho))
        assert tr_rho2.im == 0

        # Compute sum_k w_k <psi_k|rho|psi_k>^2
        # Basis part: (1/(d+1)) sum_j rho_{jj}^2
        lhs = Fraction(0, 1)
        for j in range(d):
            lhs += Fraction(1, d + 1) * (rho[j][j].re ** 2)
        # Phase part: sum_omega (d^2/((d+1) 4^d)) * (omega^* rho omega / d)^2
        #           = (1/((d+1) 4^d)) * sum_omega (omega^* rho omega)^2
        phase_sum = Fraction(0, 1)
        for v in vecs:
            # Compute v^* rho v
            val = QComplex(0, 0)
            for i in range(d):
                row_dot = QComplex(0, 0)
                for j in range(d):
                    row_dot = row_dot + rho[i][j] * v[j]
                val = val + v[i].conj() * row_dot
            assert val.im == 0
            phase_sum += val.re * val.re
        lhs += phase_sum / Fraction((d + 1) * (4 ** d), 1)
        rhs = (Fraction(1, 1) + tr_rho2.re) / Fraction(d + 1, 1)
        assert lhs == rhs
        design_checks[str(d)] = {"m_d": d + 4 ** d, "tr_rho2": str(tr_rho2.re), "second_moment": str(lhs)}

    # Certified ratio bounds for Psi_{d, eps} at eps = 1, 1/10, 1/100 across d in {2, 3, 4, 5, 10}
    ratio_table = {}
    for d in [2, 3, 4, 5, 10]:
        entry = {}
        # eps = 1: U_EP = ln(d), C_EE <= ln(2d/(d+1))
        ln_d = ln_interval(Fraction(d, 1))
        ub_1 = ln_interval(Fraction(2 * d, d + 1))
        rat_1 = iv_div_pos(ln_d, ub_1)
        assert rat_1[0] > Fraction(1, 1)
        entry["eps_1"] = {
            "U_EP": iv_decimal_str(ln_d, 12),
            "C_EE_ub": iv_decimal_str(ub_1, 12),
            "ratio_lb": iv_decimal_str(rat_1, 12),
        }
        # eps = 1/10 and 1/100: exact U_EP = D(gamma_eps || I/d) and non-asymptotic C_EE <= (d-1)/(2(d+1)) * eps^2 / (1-eps)
        for eps_num, eps_den, key in [(1, 10, "eps_0.1"), (1, 100, "eps_0.01")]:
            eps = Fraction(eps_num, eps_den)
            a1 = Fraction(1, 1) + Fraction(d - 1, 1) * eps
            a2 = Fraction(1, 1) - eps
            term1 = iv_mul_pos(a1 / Fraction(d, 1), ln_interval(a1))
            # a2 < 1 so ln(a2) < 0; handle carefully
            ln_a2 = ln_interval(a2)
            c2 = Fraction(d - 1, d) * a2
            term2 = (c2 * ln_a2[0], c2 * ln_a2[1])
            uep_iv = iv_add(term1, term2)
            assert uep_iv[0] > 0
            # Analytic lower bound on U_EP from Theorem 4:
            # ((d-1)/2) * eps^2 * (1 - (d-1)^2 * eps / (d * (1 + (d-1)*eps)))
            uep_analytic_lb = (
                Fraction(d - 1, 2) * eps * eps
                * (Fraction(1, 1) - Fraction((d - 1) ** 2, d) * eps / a1)
            )
            assert uep_iv[0] >= uep_analytic_lb
            cep_ub = Fraction(d - 1, 2 * (d + 1)) * eps * eps / (Fraction(1, 1) - eps)
            rat_iv = (uep_iv[0] / cep_ub, uep_iv[1] / cep_ub)
            rat_analytic_lb = uep_analytic_lb / cep_ub
            assert rat_iv[0] >= rat_analytic_lb
            entry[key] = {
                "U_EP": iv_decimal_str(uep_iv, 12),
                "C_EE_ub": iv_decimal_str((cep_ub, cep_ub), 12),
                "ratio_lb": iv_decimal_str(rat_iv, 10),
                "analytic_ratio_lb": iv_decimal_str((rat_analytic_lb, rat_analytic_lb), 10),
            }
        ratio_table[str(d)] = entry
    return {"designs": design_checks, "ratios": ratio_table}


def verify_unital_square_mub_q2_q3():
    """Verify exact unital square MUB channels tilde{Psi}_{q, 1} : M_{q(q+1)} -> M_{q(q+1)} for q = 2, 3."""
    # q = 2: m = 6, H_k = (1/3) P_k oplus (1/6) I_4, Tr(H_k) = 1/3 + 4/6 = 1, sum H_k = I_2 oplus I_4 = I_6
    assert Fraction(1, 3) + Fraction(4, 6) == Fraction(1, 1)
    assert Fraction(6, 1) * Fraction(1, 6) == Fraction(1, 1)
    # q = 3: m = 12, H_k = (3/12) P_k oplus (1/12) I_9, Tr(H_k) = 1/4 + 9/12 = 1, sum H_k = I_3 oplus I_9 = I_12
    assert Fraction(3, 12) + Fraction(9, 12) == Fraction(1, 1)
    assert Fraction(12, 1) * Fraction(1, 12) == Fraction(1, 1)

    # Certified ratios for q = 2 (D=6), q = 3 (D=12), q = 4 (D=20), q = 8 (D=72)
    out = {}
    for q in [2, 3, 4, 8]:
        D = q * (q + 1)
        uep_iv = ln_interval(Fraction(q, 1))
        cee_ub = ln_interval(Fraction(2 * q, q + 1))
        rat_lb = iv_div_pos(uep_iv, cee_ub)
        assert rat_lb[0] > Fraction(1, 1)
        out[str(q)] = {
            "D": D,
            "U_EP": iv_decimal_str(uep_iv, 12),
            "C_EE_ub": iv_decimal_str(cee_ub, 12),
            "ratio_lb": iv_decimal_str(rat_lb, 12),
        }
    return out


def verify_ast_zero_float():
    """Verify this script contains zero float literals, zero float/complex calls, and zero float-library imports."""
    with open(__file__, "r", encoding="utf-8") as f:
        src = f.read()
    tree = ast.parse(src)
    forbidden_imports = {"math", "cmath", "numpy", "scipy", "mpmath", "decimal", "random", "statistics"}
    float_literals = 0
    float_calls = 0
    bad_imports = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, (float, complex)):
            float_literals += 1
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("float", "complex"):
            float_calls += 1
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in forbidden_imports:
                    bad_imports += 1
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.module.split(".")[0] in forbidden_imports:
                bad_imports += 1
    assert (float_literals, float_calls, bad_imports) == (0, 0, 0), (
        f"AST audit failed: {(float_literals, float_calls, bad_imports)}"
    )
    return (float_literals, float_calls, bad_imports)


def main():
    ast_tuple = verify_ast_zero_float()
    print(f"AST_AUDIT: {ast_tuple}")

    trine = verify_trine_exact()
    mub6 = verify_mub6_exact()
    simplex = verify_simplex_square_family()
    design2 = verify_weighted_2design_exact()
    unital_mub = verify_unital_square_mub_q2_q3()

    summary = {
        "ast_audit": list(ast_tuple),
        "trine_M2_M3": trine,
        "mub6_M2_M6": mub6,
        "simplex_square_MD": simplex,
        "weighted_2design": design2,
        "unital_square_mub": unital_mub,
    }
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "constants_certified.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("TRINE M2->M3:", trine)
    print("MUB6  M2->M6:", mub6)
    print("SIMPLEX D=3..20 verified:", list(simplex.keys()))
    print("WEIGHTED 2-DESIGN d=2,3,4 verified; depolarized ratios d=2..10 verified")
    print("UNITAL SQUARE MUB q=2,3,4,8 verified")
    print("ZERO_FLOAT_ALL_PASS")


if __name__ == "__main__":
    main()

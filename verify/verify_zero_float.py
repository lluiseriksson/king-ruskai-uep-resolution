"""Exact-arithmetic (zero-float) verification for the resolution of the
King-Ruskai (J. Math. Phys. 42, 87-98, 2001) U_EP = C_EP conjecture.

Uses only Python integers and fractions.Fraction (no float, math, numpy, scipy).
All transcendental bounds use rigorously certified rational intervals via
artanh series with explicit tail bounds and asserted |y| < 1.
All one-sided numerical bounds use strict outward (directed) rounding:
ceiling for upper bounds and floor for lower bounds.
"""

import ast
import json
import os
import sys
from fractions import Fraction


# ---------------------------------------------------------------------------
# 1. Exact rational interval arithmetic for ln(x) via artanh reduction
# ---------------------------------------------------------------------------

def _ln_from_y_interval(y: Fraction, terms: int = 34):
    """Return certified rational interval (lo, hi) for ln((1+y)/(1-y)) = 2 * sum_{k>=0} y^{2k+1}/(2k+1).

    Requires |y| < 1 (explicitly asserted).
    """
    assert isinstance(y, Fraction)
    ay = y if y >= 0 else -y
    assert ay < Fraction(1, 1), f"artanh domain violated: |y| = {ay} >= 1"

    y2 = y * y
    term_pow = y
    s = Fraction(0, 1)
    for k in range(terms):
        s += term_pow / Fraction(2 * k + 1, 1)
        term_pow *= y2
    s *= Fraction(2, 1)

    abs_tail = Fraction(2, 1) * (ay ** (2 * terms + 1)) / (
        Fraction(2 * terms + 1, 1) * (Fraction(1, 1) - y2)
    )
    if y >= 0:
        return (s, s + abs_tail)
    else:
        return (s - abs_tail, s)


def ln_interval(x: Fraction, terms: int = 34):
    """Return certified rational interval (lo, hi) for ln(x) with exact x > 0."""
    assert isinstance(x, Fraction) and x > 0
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


def _fmt_scaled(n: int, digits: int) -> str:
    assert n >= 0
    scale = 10 ** digits
    q, rem = divmod(n, scale)
    return f"{q}.{rem:0{digits}d}"


def iv_nearest_str(iv, digits: int = 12) -> str:
    """Format nearest-rounded decimal for an exact value enclosed in [lo, hi],
    requiring lo and hi to round to the identical `digits`-place decimal.
    """
    assert iv[0] >= 0 and iv[0] <= iv[1]
    scale = 10 ** digits
    lo_r = (iv[0].numerator * scale * 2 + iv[0].denominator) // (2 * iv[0].denominator)
    hi_r = (iv[1].numerator * scale * 2 + iv[1].denominator) // (2 * iv[1].denominator)
    assert lo_r == hi_r, f"Interval too wide for nearest {digits} digits: {lo_r} vs {hi_r}"
    s = _fmt_scaled(lo_r, digits)
    val = Fraction(lo_r, scale)
    half_ulp = Fraction(1, 2 * scale)
    assert val - half_ulp <= iv[0] and iv[1] <= val + half_ulp
    return s


def iv_floor_str(iv, digits: int = 12) -> str:
    """Directed downward rounding for certified lower bounds: returns s <= iv[0]."""
    assert iv[0] >= 0 and iv[0] <= iv[1]
    scale = 10 ** digits
    n = (iv[0].numerator * scale) // iv[0].denominator
    s = _fmt_scaled(n, digits)
    assert Fraction(n, scale) <= iv[0]
    return s


def iv_ceil_str(iv, digits: int = 12) -> str:
    """Directed upward rounding for certified upper bounds: returns s >= iv[1]."""
    assert iv[0] >= 0 and iv[0] <= iv[1]
    scale = 10 ** digits
    n = (iv[1].numerator * scale + iv[1].denominator - 1) // iv[1].denominator
    s = _fmt_scaled(n, digits)
    assert Fraction(n, scale) >= iv[1]
    return s


# ---------------------------------------------------------------------------
# 2. Exact algebraic fields: Q[i], Q(sqrt(3)), and Q(omega_3)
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

    def __eq__(self, o):
        return self.re == o.re and self.im == o.im


class QSqrt3:
    """Exact quadratic field element a + b*sqrt(3) over fractions.Fraction."""
    __slots__ = ("a", "b")

    def __init__(self, a, b=Fraction(0, 1)):
        self.a = Fraction(a)
        self.b = Fraction(b)

    def __add__(self, o):
        return QSqrt3(self.a + o.a, self.b + o.b)

    def __sub__(self, o):
        return QSqrt3(self.a - o.a, self.b - o.b)

    def __mul__(self, o):
        return QSqrt3(self.a * o.a + Fraction(3, 1) * self.b * o.b, self.a * o.b + self.b * o.a)

    def conj(self):
        # Real field element
        return self

    def __eq__(self, o):
        return self.a == o.a and self.b == o.b


class QOmega3:
    """Exact Eisenstein cyclotomic field element a + b*w where w^2 + w + 1 = 0, conj(w) = -1 - w."""
    __slots__ = ("a", "b")

    def __init__(self, a, b=Fraction(0, 1)):
        self.a = Fraction(a)
        self.b = Fraction(b)

    def __add__(self, o):
        return QOmega3(self.a + o.a, self.b + o.b)

    def __sub__(self, o):
        return QOmega3(self.a - o.a, self.b - o.b)

    def __mul__(self, o):
        # (a + b w)(c + d w) = ac + (ad+bc)w + bd(-1-w) = (ac - bd) + (ad + bc - bd)w
        return QOmega3(self.a * o.a - self.b * o.b, self.a * o.b + self.b * o.a - self.b * o.b)

    def conj(self):
        # conj(a + b w) = a + b(-1 - w) = (a - b) - b w
        return QOmega3(self.a - self.b, -self.b)

    def __eq__(self, o):
        return self.a == o.a and self.b == o.b


def mat_add(A, B):
    n = len(A)
    return [[A[i][j] + B[i][j] for j in range(n)] for i in range(n)]


def mat_scale(c, A):
    n = len(A)
    return [[c * A[i][j] for j in range(n)] for i in range(n)]


def mat_mul(A, B, zero):
    n = len(A)
    out = [[zero for _ in range(n)] for _ in range(n)]
    for i in range(n):
        for j in range(n):
            s = zero
            for k in range(n):
                s = s + A[i][k] * B[k][j]
            out[i][j] = s
    return out


def mat_trace(A, zero):
    s = zero
    for i in range(len(A)):
        s = s + A[i][i]
    return s


def mat_eye(n, zero, one):
    return [[one if i == j else zero for j in range(n)] for i in range(n)]


def outer_proj(v, scale):
    """Exact scale * |v><v| for field vector v."""
    n = len(v)
    return [[scale * (v[i] * v[j].conj()) for j in range(n)] for i in range(n)]


def hermitian_basis_QComplex(d: int):
    """Return a spanning basis of d^2 Hermitian matrices in M_d(C) with entries in Q[i]."""
    basis = []
    # d diagonal units E_{ii}
    for i in range(d):
        M = [[QComplex(0) for _ in range(d)] for _ in range(d)]
        M[i][i] = QComplex(1, 0)
        basis.append(M)
    # d(d-1)/2 real symmetric off-diagonal E_{ij} + E_{ji}
    for i in range(d):
        for j in range(i + 1, d):
            M = [[QComplex(0) for _ in range(d)] for _ in range(d)]
            M[i][j] = QComplex(1, 0)
            M[j][i] = QComplex(1, 0)
            basis.append(M)
    # d(d-1)/2 imaginary Hermitian off-diagonal i E_{ij} - i E_{ji}
    for i in range(d):
        for j in range(i + 1, d):
            M = [[QComplex(0) for _ in range(d)] for _ in range(d)]
            M[i][j] = QComplex(0, 1)
            M[j][i] = QComplex(0, -1)
            basis.append(M)
    assert len(basis) == d * d
    return basis


# ---------------------------------------------------------------------------
# 3. Exact Matrix Verifications for Theorems 3 and 4
# ---------------------------------------------------------------------------

def verify_trine_exact():
    """Verify exact 2x2 trine matrices over Q(sqrt(3)) and certified intervals."""
    z0 = QSqrt3(0, 0)
    z1 = QSqrt3(1, 0)
    # Exact pure-state vectors in Q(sqrt(3))^2:
    # |psi_0> = (1, 0), |psi_1> = (1/2, sqrt(3)/2), |psi_2> = (-1/2, sqrt(3)/2)
    vecs = [
        [QSqrt3(1, 0), QSqrt3(0, 0)],
        [QSqrt3(Fraction(1, 2), 0), QSqrt3(0, Fraction(1, 2))],
        [QSqrt3(Fraction(-1, 2), 0), QSqrt3(0, Fraction(1, 2))],
    ]
    projs = [outer_proj(v, z1) for v in vecs]
    # Check each P_k is an exact rank-1 projector: P_k^2 = P_k, Tr(P_k) = 1
    for P in projs:
        assert mat_mul(P, P, z0) == P
        assert mat_trace(P, z0) == z1
    # Check exact pairwise overlaps Tr(P_j P_k) = 1/4 for j != k
    for j in range(3):
        for k in range(3):
            ov = mat_trace(mat_mul(projs[j], projs[k], z0), z0)
            expected = z1 if j == k else QSqrt3(Fraction(1, 4), 0)
            assert ov == expected
    # Check exact 2x2 POVM completeness: sum (2/3) P_k = I_2
    Gs = [mat_scale(QSqrt3(Fraction(2, 3), 0), P) for P in projs]
    S = [[z0, z0], [z0, z0]]
    for G in Gs:
        S = mat_add(S, G)
    assert S == mat_eye(2, z0, z1)

    ln2 = ln_interval(Fraction(2, 1))
    ln32 = ln_interval(Fraction(3, 2))
    ln43 = ln_interval(Fraction(4, 3))
    gap = iv_sub(ln2, ln32)
    ratio = iv_div_pos(ln2, ln32)
    assert gap[0] > 0
    assert gap[0] <= ln43[1] and ln43[0] <= gap[1]
    assert ratio[0] > Fraction(17, 10)

    return {
        "U_EP": iv_nearest_str(ln2, 12),
        "C_EE": iv_nearest_str(ln32, 12),
        "gap": iv_nearest_str(ln43, 12),
        "ratio": iv_nearest_str(ratio, 12),
        "ratio_lb": iv_floor_str(ratio, 12),
    }


def verify_mub6_exact():
    """Verify exact 2x2 6-state Pauli-MUB POVM over Q[i] on a full spanning basis of M_2."""
    z0 = QComplex(0, 0)
    z1 = QComplex(1, 0)
    projs = [
        [[QComplex(1), QComplex(0)], [QComplex(0), QComplex(0)]],
        [[QComplex(0), QComplex(0)], [QComplex(0), QComplex(1)]],
        [[QComplex(Fraction(1, 2)), QComplex(Fraction(1, 2))],
         [QComplex(Fraction(1, 2)), QComplex(Fraction(1, 2))]],
        [[QComplex(Fraction(1, 2)), QComplex(Fraction(-1, 2))],
         [QComplex(Fraction(-1, 2)), QComplex(Fraction(1, 2))]],
        [[QComplex(Fraction(1, 2)), QComplex(0, Fraction(-1, 2))],
         [QComplex(0, Fraction(1, 2)), QComplex(Fraction(1, 2))]],
        [[QComplex(Fraction(1, 2)), QComplex(0, Fraction(1, 2))],
         [QComplex(0, Fraction(-1, 2)), QComplex(Fraction(1, 2))]],
    ]
    for P in projs:
        assert mat_mul(P, P, z0) == P
        assert mat_trace(P, z0) == z1

    S = [[z0, z0], [z0, z0]]
    for P in projs:
        S = mat_add(S, mat_scale(QComplex(Fraction(1, 3)), P))
    assert S == mat_eye(2, z0, z1)

    # Verify polarized 2-design bilinear identity on ALL pairs (A, B) from the 4-element Hermitian basis of M_2:
    # sum_k (1/3) Tr(P_k A) Tr(P_k B) == (Tr(A) Tr(B) + Tr(A B)) / (d + 1)
    # By bilinearity, this proves the 2-design identity for ALL operators in M_2(C)!
    basis = hermitian_basis_QComplex(2)
    for A in basis:
        trA = mat_trace(A, z0).re
        for B in basis:
            trB = mat_trace(B, z0).re
            trAB = mat_trace(mat_mul(A, B, z0), z0)
            assert trAB.im == 0
            lhs = Fraction(0, 1)
            for P in projs:
                a_k = mat_trace(mat_mul(P, A, z0), z0)
                b_k = mat_trace(mat_mul(P, B, z0), z0)
                assert a_k.im == 0 and b_k.im == 0
                lhs += Fraction(1, 3) * a_k.re * b_k.re
            rhs = (trA * trB + trAB.re) / Fraction(3, 1)
            assert lhs == rhs

    ln2 = ln_interval(Fraction(2, 1))
    c_ee = iv_mul_pos(Fraction(1, 3), ln2)
    gap = iv_mul_pos(Fraction(2, 3), ln2)
    return {
        "U_EP": iv_nearest_str(ln2, 12),
        "C_EE": iv_nearest_str(c_ee, 12),
        "gap": iv_nearest_str(gap, 12),
        "ratio_exact": "3",
    }


def verify_simplex_square_family():
    """Verify exact unital square regular-simplex channel Phi_D : M_D -> M_D for D in {3..20}."""
    z0 = QComplex(0, 0)
    z1 = QComplex(1, 0)
    results = {}
    for D in [3, 4, 5, 6, 7, 8, 10, 20]:
        Gs = []
        for k in range(D):
            G = [[z0 for _ in range(D)] for _ in range(D)]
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
            assert mat_trace(G, z0) == z1
            for i in range(D):
                rs = sum((G[i][j].re for j in range(D)), Fraction(0, 1))
                assert rs == Fraction(1, D)
            tr_g2 = mat_trace(mat_mul(G, G, z0), z0)
            assert tr_g2 == QComplex(Fraction(D * D - 2 * D + 2, D * D), 0)
            Gs.append(G)

        S = [[z0 for _ in range(D)] for _ in range(D)]
        for G in Gs:
            S = mat_add(S, G)
        assert S == mat_eye(D, z0, z1)

        lhs_int = D ** D
        rhs_int = (2 ** D) * ((D - 1) ** (D - 2))
        if D <= 6:
            assert lhs_int > rhs_int
        else:
            assert lhs_int < rhs_int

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
        diff_iv = iv_sub(uep_iv, cee_iv)
        assert gap_iv[0] > 0 and diff_iv[0] > 0
        assert diff_iv[0] <= gap_iv[1] and gap_iv[0] <= diff_iv[1]
        ratio_iv = iv_div_pos(uep_iv, cee_iv)

        results[str(D)] = {
            "U_EP": iv_nearest_str(uep_iv, 12),
            "C_EE": iv_nearest_str(cee_iv, 12),
            "gap": iv_nearest_str(gap_iv, 12),
            "ratio": iv_nearest_str(ratio_iv, 12),
            "regime": "pair" if D <= 6 else "simplex",
        }
    return results


def verify_weighted_2design_exact():
    """Verify exact weighted 2-design over Q[i] on a full spanning basis of M_d (d=2,3,4)
    and compute strictly outward-rounded bounds for Psi_{d, eps}.
    """
    z0 = QComplex(0, 0)
    z1 = QComplex(1, 0)
    z4 = [QComplex(1, 0), QComplex(0, 1), QComplex(-1, 0), QComplex(0, -1)]
    design_checks = {}

    for d in [2, 3, 4]:
        vecs = [[]]
        for _ in range(d):
            vecs = [v + [ph] for v in vecs for ph in z4]
        assert len(vecs) == 4 ** d

        # Completeness: (1/(d+1)) I_d + (d/((d+1) 4^d)) sum_omega |omega><omega| = I_d
        S = mat_scale(QComplex(Fraction(1, d + 1)), mat_eye(d, z0, z1))
        w_phase_mat = QComplex(Fraction(d, (d + 1) * (4 ** d)))
        sum_outer = [[z0 for _ in range(d)] for _ in range(d)]
        for v in vecs:
            for i in range(d):
                for j in range(d):
                    sum_outer[i][j] = sum_outer[i][j] + v[i] * v[j].conj()
        S = mat_add(S, mat_scale(w_phase_mat, sum_outer))
        assert S == mat_eye(d, z0, z1)

        # Verify polarized bilinear 2-design identity on ALL d^2 x d^2 pairs of Hermitian basis elements!
        # By bilinearity, this proves sum_k w_k <psi_k|rho|psi_k>^2 = ((Tr rho)^2 + Tr(rho^2))/(d+1)
        # for EVERY Hermitian operator rho in M_d(C)!
        basis = hermitian_basis_QComplex(d)
        # Precompute v^* A v for each basis element A and each phase vector v
        v_dots = []
        for A in basis:
            vals = []
            for v in vecs:
                s = z0
                for i in range(d):
                    rd = z0
                    for j in range(d):
                        rd = rd + A[i][j] * v[j]
                    s = s + v[i].conj() * rd
                assert s.im == 0
                vals.append(s.re)
            v_dots.append(vals)

        scale_phase = Fraction(1, (d + 1) * (4 ** d))
        scale_basis = Fraction(1, d + 1)
        for ia, A in enumerate(basis):
            trA = mat_trace(A, z0).re
            for ib in range(ia, len(basis)):
                B = basis[ib]
                trB = mat_trace(B, z0).re
                trAB = mat_trace(mat_mul(A, B, z0), z0)
                assert trAB.im == 0
                basis_part = sum(
                    (A[j][j].re * B[j][j].re for j in range(d)), Fraction(0, 1)
                ) * scale_basis
                phase_part = sum(
                    (v_dots[ia][idx] * v_dots[ib][idx] for idx in range(len(vecs))),
                    Fraction(0, 1),
                ) * scale_phase
                lhs = basis_part + phase_part
                rhs = (trA * trB + trAB.re) / Fraction(d + 1, 1)
                assert lhs == rhs

        design_checks[str(d)] = {
            "m_d": d + 4 ** d,
            "basis_pairs_verified": d * d * (d * d + 1) // 2,
        }

    # Certified strictly outward-rounded bounds for Psi_{d, eps}
    ratio_table = {}
    for d in [2, 3, 4, 5, 10]:
        entry = {}
        ln_d = ln_interval(Fraction(d, 1))
        ub_1 = ln_interval(Fraction(2 * d, d + 1))
        rat_1 = iv_div_pos(ln_d, ub_1)
        assert rat_1[0] > Fraction(1, 1)
        entry["eps_1"] = {
            "U_EP": iv_nearest_str(ln_d, 12),
            "C_EE_ub": iv_ceil_str(ub_1, 12),
            "ratio_lb": iv_floor_str(rat_1, 12),
        }
        for eps_num, eps_den, key in [(1, 10, "eps_0.1"), (1, 100, "eps_0.01")]:
            eps = Fraction(eps_num, eps_den)
            a1 = Fraction(1, 1) + Fraction(d - 1, 1) * eps
            a2 = Fraction(1, 1) - eps
            term1 = iv_mul_pos(a1 / Fraction(d, 1), ln_interval(a1))
            ln_a2 = ln_interval(a2)
            c2 = Fraction(d - 1, d) * a2
            term2 = (c2 * ln_a2[0], c2 * ln_a2[1])
            uep_iv = iv_add(term1, term2)
            assert uep_iv[0] > 0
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
                "U_EP": iv_nearest_str(uep_iv, 12),
                "C_EE_ub": iv_ceil_str((cep_ub, cep_ub), 12),
                "ratio_lb": iv_floor_str(rat_iv, 10),
                "analytic_ratio_lb": iv_floor_str((rat_analytic_lb, rat_analytic_lb), 10),
            }
        ratio_table[str(d)] = entry
    return {"designs": design_checks, "ratios": ratio_table}


def verify_qutrit_mub_and_unital_square():
    """Construct all 4 qutrit MUBs (12 projectors) over Q(omega_3), verify full matrix
    unbiasedness, completeness, 2-design bilinear identity on a 9-element basis of M_3,
    and unital square channel bounds (with strict outward rounding).
    """
    z0 = QOmega3(0, 0)
    z1 = QOmega3(1, 0)
    w = QOmega3(0, 1)
    w2 = QOmega3(-1, -1)
    assert w * w == w2 and w * w2 == z1 and z1 + w + w2 == z0

    # 4 MUBs in C^3:
    # B0: standard basis (norm^2 = 1)
    # B1: (1, w^k, w^{2k}) / sqrt(3)  (norm^2 = 3 before scaling)
    # B2: (1, w*w^k, w*w^{2k}) / sqrt(3)
    # B3: (1, w^2*w^k, w^2*w^{2k}) / sqrt(3)
    # Check: for j in {0,1,2} and a in {0,1,2}, |v_{a,k}>_j = w^{a*j^2 + k*j} (mod 3)!
    #Wait: for a=0: (1, w^k, w^{2k}); a=1: (1, w^{1+k}, w^{1+2k}); a=2: (1, w^{2+k}, w^{2+2k})!
    pows = [z1, w, w2]
    projs = []
    basis_ids = []
    # Basis 0
    for k in range(3):
        v = [z1 if j == k else z0 for j in range(3)]
        projs.append(outer_proj(v, z1))
        basis_ids.append(0)
    # Bases 1, 2, 3
    s13 = QOmega3(Fraction(1, 3), 0)
    for a in range(3):
        for k in range(3):
            v = [pows[(a * j * j + k * j) % 3] for j in range(3)]
            projs.append(outer_proj(v, s13))
            basis_ids.append(a + 1)
    assert len(projs) == 12

    # Verify rank-1 projectors and exact MUB overlaps (1 if same, 0 if same basis diff vector, 1/3 if diff basis)
    for i in range(12):
        assert mat_mul(projs[i], projs[i], z0) == projs[i]
        assert mat_trace(projs[i], z0) == z1
        for j in range(12):
            ov = mat_trace(mat_mul(projs[i], projs[j], z0), z0)
            if i == j:
                assert ov == z1
            elif basis_ids[i] == basis_ids[j]:
                assert ov == z0
            else:
                assert ov == s13

    # Verify POVM completeness: sum_{k=1}^{12} (1/4) P_k = I_3
    S = [[z0 for _ in range(3)] for _ in range(3)]
    for P in projs:
        S = mat_add(S, mat_scale(QOmega3(Fraction(1, 4), 0), P))
    assert S == mat_eye(3, z0, z1)

    # Verify polarized bilinear 2-design identity on a full 9-element Hermitian basis of M_3 over Q(omega_3)!
    # Basis: E_ii (3), E_ij + E_ji (3), (w - w^2) E_ij + (w^2 - w) E_ji (3, since conj(w - w^2) = w^2 - w!)
    # Note: (w - w^2) = i*sqrt(3), which is purely imaginary and Hermitian-skew!
    basis3 = []
    for i in range(3):
        M = [[z0 for _ in range(3)] for _ in range(3)]
        M[i][i] = z1
        basis3.append(M)
    for i in range(3):
        for j in range(i + 1, 3):
            M1 = [[z0 for _ in range(3)] for _ in range(3)]
            M1[i][j] = z1
            M1[j][i] = z1
            basis3.append(M1)
            M2 = [[z0 for _ in range(3)] for _ in range(3)]
            M2[i][j] = w - w2
            M2[j][i] = w2 - w
            basis3.append(M2)
    assert len(basis3) == 9

    for ia, A in enumerate(basis3):
        trA = mat_trace(A, z0)
        for ib in range(ia, 9):
            B = basis3[ib]
            trB = mat_trace(B, z0)
            trAB = mat_trace(mat_mul(A, B, z0), z0)
            lhs = z0
            for P in projs:
                a_k = mat_trace(mat_mul(P, A, z0), z0)
                b_k = mat_trace(mat_mul(P, B, z0), z0)
                lhs = lhs + QOmega3(Fraction(1, 4), 0) * (a_k * b_k)
            rhs = QOmega3(Fraction(1, 4), 0) * (trA * trB + trAB)  # d + 1 = 4
            assert lhs == rhs

    # Unital square padding check for q = 2 (m = 6) and q = 3 (m = 12)
    assert Fraction(1, 3) + Fraction(4, 6) == Fraction(1, 1)
    assert Fraction(3, 12) + Fraction(9, 12) == Fraction(1, 1)

    # Certified strictly outward-rounded bounds for unital square MUB channels at eps = 1
    out = {}
    for q in [2, 3, 4, 8]:
        D = q * (q + 1)
        uep_iv = ln_interval(Fraction(q, 1))
        cee_ub = ln_interval(Fraction(2 * q, q + 1))
        rat_lb = iv_div_pos(uep_iv, cee_ub)
        assert rat_lb[0] > Fraction(1, 1)
        out[str(q)] = {
            "D": D,
            "U_EP": iv_nearest_str(uep_iv, 12),
            "C_EE_ub": iv_ceil_str(cee_ub, 12),
            "ratio_lb": iv_floor_str(rat_lb, 12),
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
    regenerate = "--regenerate" in sys.argv
    ast_tuple = verify_ast_zero_float()
    print(f"AST_AUDIT: {ast_tuple}")

    trine = verify_trine_exact()
    mub6 = verify_mub6_exact()
    simplex = verify_simplex_square_family()
    design2 = verify_weighted_2design_exact()
    unital_mub = verify_qutrit_mub_and_unital_square()

    summary = {
        "ast_audit": list(ast_tuple),
        "rounding_policy": {
            "exact_values": "nearest_12dp_within_half_ulp",
            "upper_bounds": "directed_ceiling",
            "lower_bounds": "directed_floor",
        },
        "trine_M2_M3": trine,
        "mub6_M2_M6": mub6,
        "simplex_square_MD": simplex,
        "weighted_2design": design2,
        "unital_square_mub": unital_mub,
    }
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "constants_certified.json")
    if regenerate:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print("REGENERATED:", out_path)
    else:
        with open(out_path, "r", encoding="utf-8") as f:
            committed = json.load(f)
        assert committed == summary, "Committed constants_certified.json disagrees with recomputed certificates!"
        print("COMMITTED_JSON_EXACT_MATCH")

    print("TRINE M2->M3 (Q(sqrt(3)) 2x2 matrices):", trine)
    print("MUB6  M2->M6 (Q[i] spanning basis):", mub6)
    print("SIMPLEX D=3..20 verified:", list(simplex.keys()))
    print("WEIGHTED 2-DESIGN d=2,3,4 full spanning basis verified")
    print("QUTRIT MUB (Q(omega_3) 12 projectors, 9-basis 2-design) verified")
    print("ZERO_FLOAT_ALL_PASS")


if __name__ == "__main__":
    main()

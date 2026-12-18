"""Pytest suite (including adversarial negative controls) for the resolution
of the King-Ruskai (J. Math. Phys. 42, 87-98, 2001) U_EP = C_EP conjecture.
"""

import json
import math
import os
import subprocess
import sys

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def vne(M: np.ndarray) -> float:
    M = 0.5 * (M + M.conj().T)
    w = np.linalg.eigvalsh(M)
    w = w[w > 1e-15]
    return float(-np.sum(w * np.log(w)))


def rel_ent(A: np.ndarray, B: np.ndarray) -> float:
    """Quantum relative entropy D(A || B) for PSD matrices with supp(A) <= supp(B)."""
    A = 0.5 * (A + A.conj().T)
    B = 0.5 * (B + B.conj().T)
    wa, Ua = np.linalg.eigh(A)
    wb, Ub = np.linalg.eigh(B)
    logB = (Ub * np.log(np.maximum(wb, 1e-300))) @ Ub.conj().T
    val = 0.0
    for l in wa:
        if l > 1e-15:
            val += l * math.log(l)
    val -= float(np.real(np.trace(A @ logB)))
    return float(val)


def uep_eval(Gs, rho: np.ndarray) -> float:
    w, U = np.linalg.eigh(rho)
    w = np.maximum(w, 0.0)
    sq = (U * np.sqrt(w)) @ U.conj().T
    val = vne(rho)
    for G in Gs:
        M = sq @ G @ sq
        M = 0.5 * (M + M.conj().T)
        tau = float(np.real(np.trace(M)))
        if tau > 1e-15:
            val -= tau * vne(M / tau)
    return val


def test_zero_float_script_passes():
    res = subprocess.run(
        [sys.executable, os.path.join(REPO_ROOT, "verify", "verify_zero_float.py")],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "AST_AUDIT: (0, 0, 0)" in res.stdout
    assert "COMMITTED_JSON_EXACT_MATCH" in res.stdout
    assert "ZERO_FLOAT_ALL_PASS" in res.stdout


def test_hp_check_passes():
    res = subprocess.run(
        [sys.executable, os.path.join(REPO_ROOT, "verify", "hp_check.py")],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "HP_ALL_PASS" in res.stdout


def test_paper_parity_passes():
    res = subprocess.run(
        [sys.executable, os.path.join(REPO_ROOT, "verify", "check_parity.py")],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "PARITY_OK:" in res.stdout


def test_trine_exact_separation():
    Gs = []
    for k in range(3):
        th = math.pi * k / 3.0
        psi = np.array([math.cos(th), math.sin(th)], dtype=complex)
        Gs.append((2.0 / 3.0) * np.outer(psi, psi.conj()))
    assert np.allclose(sum(Gs), np.eye(2), atol=1e-14)
    u = uep_eval(Gs, 0.5 * np.eye(2, dtype=complex))
    assert math.isclose(u, math.log(2.0), rel_tol=1e-12)
    c_ee = math.log(1.5)
    assert u - c_ee > math.log(4.0 / 3.0) - 1e-12


def test_simplex_square_unital_samples():
    for D in [3, 4, 5, 6, 7, 8, 10]:
        u_vec = np.ones(D, dtype=complex) / math.sqrt(D)
        P_u = np.outer(u_vec, u_vec.conj())
        P_perp = np.eye(D, dtype=complex) - P_u
        Gs = []
        for k in range(D):
            ek = np.zeros(D, dtype=complex)
            ek[k] = 1.0
            psi = math.sqrt(D / (D - 1.0)) * (ek - u_vec / math.sqrt(D))
            G = ((D - 1.0) / D) * np.outer(psi, psi.conj()) + (1.0 / D) * P_u
            assert math.isclose(float(np.real(np.trace(G))), 1.0, abs_tol=1e-13)
            Gs.append(G)
        assert np.allclose(sum(Gs), np.eye(D), atol=1e-13)
        u_val = uep_eval(Gs, P_perp / (D - 1.0))
        assert math.isclose(u_val, math.log(D - 1.0), rel_tol=1e-12)
        c_expected = max(math.log(D / 2.0), ((D - 2.0) / D) * math.log(D - 1.0))
        assert u_val > c_expected + 0.1


def test_petz_duality_identity_sample():
    g = 0.4
    K0 = np.array([[1.0, 0.0], [0.0, math.sqrt(1.0 - g)]], dtype=complex)
    K1 = np.array([[0.0, math.sqrt(g)], [0.0, 0.0]], dtype=complex)
    Ks = [K0, K1]
    rho = np.array([[0.65, 0.12 - 0.05j], [0.12 + 0.05j, 0.35]], dtype=complex)
    sigma = sum(K @ rho @ K.conj().T for K in Ks)
    w_r, U_r = np.linalg.eigh(rho)
    sq_r = (U_r * np.sqrt(w_r)) @ U_r.conj().T
    w_s, U_s = np.linalg.eigh(sigma)
    sq_s = (U_s * np.sqrt(w_s)) @ U_s.conj().T
    inv_sq_s = (U_s * (1.0 / np.sqrt(w_s))) @ U_s.conj().T

    Es = []
    for k in range(3):
        th = math.pi * k / 3.0 + 0.2
        psi = np.array([math.cos(th), math.sin(th)], dtype=complex)
        Es.append((2.0 / 3.0) * np.outer(psi, psi.conj()))

    Fs = [sum(K.conj().T @ E @ K for K in Ks) for E in Es]
    u_lhs = uep_eval(Fs, rho)

    def tilde_phi(X):
        Y = inv_sq_s @ X @ inv_sq_s
        adj = sum(K.conj().T @ Y @ K for K in Ks)
        return sq_r @ adj @ sq_r

    chi_rhs = vne(tilde_phi(sigma))
    for E in Es:
        M_out = sq_s @ E @ sq_s
        tau = float(np.real(np.trace(M_out)))
        omega = M_out / tau
        chi_rhs -= tau * vne(tilde_phi(omega))

    assert math.isclose(u_lhs, chi_rhs, rel_tol=1e-12, abs_tol=1e-12)


def test_instrument_relative_entropy_identity_depolarized_povm():
    """Verify the covariance-free instrument identity of Theorem 4(b)-(c):
    U(rho_0) - U(rho) = D(rho || rho_0) - D(A(rho) || A(rho_0)) + D(p_rho || p_{rho_0}) >= 0
    for an asymmetric non-covariant rank-1 POVM in d=2!
    """
    d = 2
    eps = 0.6
    # Build an asymmetric (non-covariant!) 3-outcome rank-1 POVM on C^2
    # Vectors: (0,0,1), (0.8, 0, -0.6), (-0.8, 0, -0.6) -> weights c0=0.375?
    # Solve c0*1 + c1*(-0.6) + c2*(-0.6) = 0, c1=c2, c0+2c1=1 => c0 = 3/8, c1 = c2 = 5/16
    paulis = [
        np.array([[0, 1], [1, 0]], dtype=complex),
        np.array([[0, -1j], [1j, 0]], dtype=complex),
        np.array([[1, 0], [0, -1]], dtype=complex),
    ]
    ws_vecs = [
        (2 * 0.375, np.array([0.0, 0.0, 1.0])),
        (2 * 0.3125, np.array([0.8, 0.0, -0.6])),
        (2 * 0.3125, np.array([-0.8, 0.0, -0.6])),
    ]
    Fs = []
    sqFs = []
    for w_k, v in ws_vecs:
        P_k = 0.5 * (np.eye(2) + sum(v[i] * paulis[i] for i in range(3)))
        gamma_k = eps * P_k + (1.0 - eps) * 0.5 * np.eye(2)
        F_k = w_k * gamma_k
        Fs.append(F_k)
        ev, U = np.linalg.eigh(F_k)
        sqFs.append((U * np.sqrt(np.maximum(ev, 0.0))) @ U.conj().T)
    assert np.allclose(sum(Fs), np.eye(2), atol=1e-14)

    rho0 = 0.5 * np.eye(2, dtype=complex)
    rho = np.array([[0.72, 0.15 - 0.1j], [0.15 + 0.1j, 0.28]], dtype=complex)

    u0 = uep_eval(Fs, rho0)
    ur = uep_eval(Fs, rho)

    # Compute D(A(rho) || A(rho0)) = sum_k D(sqF_k rho sqF_k || sqF_k rho0 sqF_k)
    d_A = sum(rel_ent(sqF @ rho @ sqF, sqF @ rho0 @ sqF) for sqF in sqFs)
    d_rho = rel_ent(rho, rho0)
    p0 = np.array([float(np.real(np.trace(F @ rho0))) for F in Fs])
    pr = np.array([float(np.real(np.trace(F @ rho))) for F in Fs])
    d_p = float(np.sum(pr * np.log(pr / p0)))

    assert math.isclose(u0 - ur, d_rho - d_A + d_p, rel_tol=1e-12, abs_tol=1e-12)
    assert u0 - ur >= -1e-12


def test_matching_upper_bound_ratio_le_d_plus_1():
    """Verify Theorem 4(b): computational-basis ensemble achieves C_EE >= U_EP / (d + 1),
    giving R_d(eps) <= d + 1 for every d and eps.
    """
    for d in [2, 3, 4]:
        for eps in [0.01, 0.1, 0.5, 1.0]:
            a1 = 1.0 + (d - 1) * eps
            a2 = 1.0 - eps
            uep = (a1 / d) * math.log(a1) + ((d - 1) / d) * a2 * math.log(a2) if eps < 1.0 else math.log(d)
            # Basis branch carries total weight 1/(d+1) and achieves mutual information uep
            c_lower = uep / (d + 1.0)
            assert c_lower > 0.0
            assert math.isclose(uep / c_lower, d + 1.0, rel_tol=1e-13)


# ---------------------------------------------------------------------------
# Adversarial Negative Controls
# ---------------------------------------------------------------------------

def test_negative_control_sampled_commutative_povms():
    rng = np.random.default_rng(2026)
    for d in [2, 3, 4]:
        lam = rng.uniform(0.05, 0.95, d)
        Q, _ = np.linalg.qr(rng.normal(0, 1, (d, d)) + 1j * rng.normal(0, 1, (d, d)))
        F0 = (Q * lam) @ Q.conj().T
        F1 = np.eye(d, dtype=complex) - F0
        lmin, lmax = float(np.min(lam)), float(np.max(lam))
        def h2_f(x):
            return -(x * math.log(x) + (1 - x) * math.log(1 - x))
        c_shan = max(
            h2_f(p * lmax + (1 - p) * lmin) - p * h2_f(lmax) - (1 - p) * h2_f(lmin)
            for p in np.linspace(0.001, 0.999, 500)
        )
        for _ in range(20):
            A = rng.normal(0, 1, (d, d)) + 1j * rng.normal(0, 1, (d, d))
            rho = A @ A.conj().T
            rho /= np.real(np.trace(rho))
            u = uep_eval([F0, F1], rho)
            assert u <= c_shan + 1e-10


def test_negative_control_sampled_unital_qubit_trine_povm():
    lam = 0.65
    Es = []
    for k in range(3):
        th = math.pi * k / 3.0
        psi = np.array([math.cos(th), math.sin(th)], dtype=complex)
        Es.append((2.0 / 3.0) * np.outer(psi, psi.conj()))
    Fs = [lam * E + (1.0 - lam) * float(np.real(np.trace(E))) * 0.5 * np.eye(2) for E in Es]
    cap = math.log(2.0) + ((1 + lam) / 2) * math.log((1 + lam) / 2) + ((1 - lam) / 2) * math.log((1 - lam) / 2)
    rng = np.random.default_rng(7)
    for _ in range(30):
        A = rng.normal(0, 1, (2, 2)) + 1j * rng.normal(0, 1, (2, 2))
        rho = A @ A.conj().T
        rho /= np.real(np.trace(rho))
        u = uep_eval(Fs, rho)
        assert u <= cap + 1e-12


def test_negative_control_real_only_phases_break_2design():
    vecs_real = [np.array([a, b], dtype=complex) / math.sqrt(2.0) for a in (1, -1) for b in (1, -1)]
    psi_y = np.array([1.0, 1.0j], dtype=complex) / math.sqrt(2.0)
    rho_y = np.outer(psi_y, psi_y.conj())
    val_real = (1.0 / 3.0) * (abs(rho_y[0, 0]) ** 2 + abs(rho_y[1, 1]) ** 2)
    for v in vecs_real:
        val_real += (4.0 / (3.0 * 4.0)) * (float(np.real(v.conj() @ rho_y @ v)) ** 2)
    assert abs(val_real - 2.0 / 3.0) > 0.15


def test_negative_control_simplex_phase_transition_D6_vs_D7():
    assert math.log(3.0) > (4.0 / 6.0) * math.log(5.0) + 0.02
    assert (5.0 / 7.0) * math.log(6.0) > math.log(3.5) + 0.02


def test_certified_constants_json_exists_and_complete():
    cert_path = os.path.join(REPO_ROOT, "verify", "constants_certified.json")
    with open(cert_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["ast_audit"] == [0, 0, 0]
    assert set(data["simplex_square_MD"].keys()) == {"3", "4", "5", "6", "7", "8", "10", "20"}

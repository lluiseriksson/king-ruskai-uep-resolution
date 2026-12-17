"""Pytest suite (including adversarial negative controls) for the resolution
of the King-Ruskai (J. Math. Phys. 42, 87-98, 2001) U_EP = C_EP conjecture.
"""

import json
import math
import os
import subprocess
import sys

import numpy as np
import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def vne(M: np.ndarray) -> float:
    M = 0.5 * (M + M.conj().T)
    w = np.linalg.eigvalsh(M)
    w = w[w > 1e-15]
    return float(-np.sum(w * np.log(w)))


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
    assert "ZERO_FLOAT_ALL_PASS" in res.stdout


def test_hp_check_passes():
    res = subprocess.run(
        [sys.executable, os.path.join(REPO_ROOT, "verify", "hp_check.py")],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "HP_ALL_PASS" in res.stdout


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


def test_simplex_square_unital_all_D():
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
            # Unitality: Tr(G_k) = 1
            assert math.isclose(float(np.real(np.trace(G))), 1.0, abs_tol=1e-13)
            Gs.append(G)
        assert np.allclose(sum(Gs), np.eye(D), atol=1e-13)
        u_val = uep_eval(Gs, P_perp / (D - 1.0))
        assert math.isclose(u_val, math.log(D - 1.0), rel_tol=1e-12)
        c_expected = max(math.log(D / 2.0), ((D - 2.0) / D) * math.log(D - 1.0))
        assert u_val > c_expected + 0.1


def test_petz_duality_identity():
    """Verify Theorem 1(b): U(rho, M; Phi) = chi_sigma(tilde{Phi}_rho) on a non-unital qubit channel."""
    # Amplitude damping gamma = 0.4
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

    # 3-outcome trine POVM on output
    Es = []
    for k in range(3):
        th = math.pi * k / 3.0 + 0.2
        psi = np.array([math.cos(th), math.sin(th)], dtype=complex)
        Es.append((2.0 / 3.0) * np.outer(psi, psi.conj()))

    Fs = [sum(K.conj().T @ E @ K for K in Ks) for E in Es]
    u_lhs = uep_eval(Fs, rho)

    # Dual ensemble {(tau_b, omega_b)} with sum tau_b omega_b = sigma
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


# ---------------------------------------------------------------------------
# Adversarial Negative Controls
# ---------------------------------------------------------------------------

def test_negative_control_commutative_povm_never_exceeds_cep():
    """Adversarial control (Theorem 1(c)): for any 2-outcome (hence commuting) POVM,
    sup_rho U(rho, M; Phi) cannot exceed C_Shan(M o Phi).
    """
    # Take arbitrary non-commuting Hermitian F0 with spectrum in [0, 1], F1 = I - F0
    rng = np.random.default_rng(2026)
    for d in [2, 3, 4]:
        # Random eigenvalues in [0, 1]
        lam = rng.uniform(0.05, 0.95, d)
        # Random unitary
        Q, _ = np.linalg.qr(rng.normal(0, 1, (d, d)) + 1j * rng.normal(0, 1, (d, d)))
        F0 = (Q * lam) @ Q.conj().T
        F1 = np.eye(d, dtype=complex) - F0
        # Classical binary-output channel capacity of P(0|i) = lam_i, P(1|i) = 1 - lam_i
        # is achieved by mixing the two extreme rows lam_min and lam_max!
        lmin, lmax = float(np.min(lam)), float(np.max(lam))
        def h2_f(x):
            return -(x * math.log(x) + (1 - x) * math.log(1 - x))
        # Maximize p*0 + ... = h2(p*lmax + (1-p)*lmin) - p*h2(lmax) - (1-p)*h2(lmin)
        c_shan = max(
            h2_f(p * lmax + (1 - p) * lmin) - p * h2_f(lmax) - (1 - p) * h2_f(lmin)
            for p in np.linspace(0.001, 0.999, 500)
        )
        # Test 20 random non-commuting density matrices rho
        for _ in range(20):
            A = rng.normal(0, 1, (d, d)) + 1j * rng.normal(0, 1, (d, d))
            rho = A @ A.conj().T
            rho /= np.real(np.trace(rho))
            u = uep_eval([F0, F1], rho)
            assert u <= c_shan + 1e-10


def test_negative_control_unital_qubit_under_noncommuting_povm():
    """Adversarial control (Theorem 2): noncommuting trine/SIC POVMs on unital qubit channels
    cannot exceed C_EP = ln(2) - H_2((1 + lam_max)/2).
    """
    lam = 0.65
    # Depolarizing channel with factor lam: Phi^*(E) = lam E + (1-lam) Tr(E) I/2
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
    """Adversarial control (Theorem 4): replacing Z_4 = {1, i, -1, -i} by real phases {+1, -1}
    breaks the complex projective 2-design identity on complex Hermitian density matrices!
    """
    d = 2
    vecs_real = [np.array([a, b], dtype=complex) / math.sqrt(2.0) for a in (1, -1) for b in (1, -1)]
    # Pure state |+i> = (1, i)/sqrt(2) has Tr(rho^2) = 1
    psi_y = np.array([1.0, 1.0j], dtype=complex) / math.sqrt(2.0)
    rho_y = np.outer(psi_y, psi_y.conj())
    # Weighted sum with real phases only:
    val_real = (1.0 / 3.0) * (abs(rho_y[0, 0]) ** 2 + abs(rho_y[1, 1]) ** 2)
    for v in vecs_real:
        val_real += (4.0 / (3.0 * 4.0)) * (float(np.real(v.conj() @ rho_y @ v)) ** 2)
    target = (1.0 + 1.0) / 3.0  # 2/3
    # Real phases give 1/2 != 2/3!
    assert abs(val_real - target) > 0.15


def test_negative_control_simplex_phase_transition_D6_vs_D7():
    """Adversarial control (Theorem 3): verify the exact regime switch between D=6 and D=7."""
    # At D=6, pair regime log(6/2) beats simplex regime (4/6) log(5)
    assert math.log(3.0) > (4.0 / 6.0) * math.log(5.0) + 0.02
    # At D=7, simplex regime (5/7) log(6) beats pair regime log(7/2)
    assert (5.0 / 7.0) * math.log(6.0) > math.log(3.5) + 0.02


def test_certified_constants_json_exists_and_complete():
    cert_path = os.path.join(REPO_ROOT, "verify", "constants_certified.json")
    with open(cert_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["ast_audit"] == [0, 0, 0]
    assert set(data["simplex_square_MD"].keys()) == {"3", "4", "5", "6", "7", "8", "10", "20"}

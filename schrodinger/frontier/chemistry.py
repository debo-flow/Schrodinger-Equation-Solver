"""Minimal-Basis STO-3G Quantum Chemistry: RHF, UHF, MP2, FCI, CIS, CCSD & BFGS (Labs 25 & 48)."""
from __future__ import annotations
import math
from typing import Any, Dict
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import erf

_STO3G_1S_ALPHA = np.array([0.109818, 0.405771, 2.227660], dtype=np.float64)
_STO3G_1S_COEFF = np.array([0.444635, 0.535328, 0.154329], dtype=np.float64)


def _boys_f0(t: float) -> float:
    if t < 1e-7:
        return 1.0 - t / 3.0 + (t * t) / 10.0 - (t ** 3) / 42.0
    return 0.5 * math.sqrt(math.pi / t) * float(erf(math.sqrt(t)))


def _sto3g_2e_diatomic_integrals(R: float, za: float, zb: float, zeta_a: float, zeta_b: float) -> Dict[str, Any]:
    alphas = [_STO3G_1S_ALPHA * (zeta_a ** 2), _STO3G_1S_ALPHA * (zeta_b ** 2)]
    coeffs = [
        _STO3G_1S_COEFF * ((2.0 * alphas[0] / math.pi) ** 0.75),
        _STO3G_1S_COEFF * ((2.0 * alphas[1] / math.pi) ** 0.75),
    ]
    centers = np.array([0.0, float(R)], dtype=np.float64)
    charges = np.array([float(za), float(zb)], dtype=np.float64)

    S = np.zeros((2, 2), dtype=np.float64)
    T = np.zeros((2, 2), dtype=np.float64)
    V = np.zeros((2, 2), dtype=np.float64)
    ERI = np.zeros((2, 2, 2, 2), dtype=np.float64)

    for i in range(2):
        for j in range(2):
            rab2 = (centers[i] - centers[j]) ** 2
            for p in range(3):
                a, da = alphas[i][p], coeffs[i][p]
                for q in range(3):
                    b, db = alphas[j][q], coeffs[j][q]
                    ab = a + b
                    mu = a * b / ab
                    pref = da * db
                    ov = ((math.pi / ab) ** 1.5) * math.exp(-mu * rab2)
                    S[i, j] += pref * ov
                    T[i, j] += pref * mu * (3.0 - 2.0 * mu * rab2) * ov
                    rp = (a * centers[i] + b * centers[j]) / ab
                    for c_idx in range(2):
                        rpc2 = (rp - centers[c_idx]) ** 2
                        V[i, j] += pref * (-charges[c_idx]) * (2.0 * math.pi / ab) * math.exp(-mu * rab2) * _boys_f0(ab * rpc2)

    for i in range(2):
        for j in range(2):
            rab2 = (centers[i] - centers[j]) ** 2
            for k in range(2):
                for l in range(2):
                    rcd2 = (centers[k] - centers[l]) ** 2
                    val = 0.0
                    for p in range(3):
                        a, da = alphas[i][p], coeffs[i][p]
                        for q in range(3):
                            b, db = alphas[j][q], coeffs[j][q]
                            ab = a + b
                            mu_ab = a * b / ab
                            rp = (a * centers[i] + b * centers[j]) / ab
                            fac_ab = da * db * math.exp(-mu_ab * rab2)
                            for r in range(3):
                                c, dc = alphas[k][r], coeffs[k][r]
                                for s in range(3):
                                    d, dd = alphas[l][s], coeffs[l][s]
                                    cd = c + d
                                    mu_cd = c * d / cd
                                    rq = (c * centers[k] + d * centers[l]) / cd
                                    fac_cd = dc * dd * math.exp(-mu_cd * rcd2)
                                    rpq2 = (rp - rq) ** 2
                                    t_arg = (ab * cd / (ab + cd)) * rpq2
                                    val += (
                                        fac_ab * fac_cd
                                        * (2.0 * (math.pi ** 2.5) / (ab * cd * math.sqrt(ab + cd)))
                                        * _boys_f0(t_arg)
                                    )
                    ERI[i, j, k, l] = val

    return {"S": S, "T": T, "V": V, "H_core": T + V, "ERI": ERI, "V_nn": (float(za) * float(zb)) / float(R)}


def solve_diatomic_sto3g(molecule: str = "h2", R: float = 1.40) -> Dict[str, Any]:
    """Solves STO-3G RHF, UHF, MP2, and Full CI (FCI) for H2 or HeH+ at bond length R [a0]."""
    mol = molecule.lower()
    if mol == "h2":
        za, zb, zeta_a, zeta_b = 1.0, 1.0, 1.24, 1.24
    elif mol in ("heh", "heh+"):
        za, zb, zeta_a, zeta_b = 2.0, 1.0, 2.0925, 1.24
    else:
        raise ValueError(f"Unsupported STO-3G diatomic: {molecule!r}. Use 'h2' or 'heh+'.")

    ints = _sto3g_2e_diatomic_integrals(float(R), za, zb, zeta_a, zeta_b)
    S, H_core, ERI, V_nn = ints["S"], ints["H_core"], ints["ERI"], ints["V_nn"]
    s_evals, s_evecs = np.linalg.eigh(S)
    X = (s_evecs * (1.0 / np.sqrt(s_evals))) @ s_evecs.T

    P = np.zeros((2, 2), dtype=np.float64)
    eps = np.zeros(2, dtype=np.float64)
    C = np.eye(2, dtype=np.float64)
    e_rhf = 0.0
    for _ in range(80):
        G = np.einsum("kl,ijkl->ij", P, ERI) - 0.5 * np.einsum("kl,ikjl->ij", P, ERI)
        F = H_core + G
        eps, Cp = np.linalg.eigh(X.T @ F @ X)
        C = X @ Cp
        P_new = 2.0 * np.outer(C[:, 0], C[:, 0])
        e_new = 0.5 * float(np.sum(P_new * (H_core + F))) + V_nn
        if np.max(np.abs(P_new - P)) < 1e-11 and abs(e_new - e_rhf) < 1e-12:
            P, e_rhf = P_new, e_new
            break
        P, e_rhf = 0.5 * P + 0.5 * P_new, e_new

    h_mo = C.T @ H_core @ C
    eri_mo = np.einsum("ia,jb,kc,ld,ijkl->abcd", C, C, C, C, ERI)
    e_mp2 = e_rhf - (eri_mo[0, 1, 0, 1] ** 2) / (2.0 * max(eps[1] - eps[0], 1e-12))

    h00 = 2.0 * h_mo[0, 0] + eri_mo[0, 0, 0, 0]
    h22 = 2.0 * h_mo[1, 1] + eri_mo[1, 1, 1, 1]
    h11 = h_mo[0, 0] + h_mo[1, 1] + eri_mo[0, 0, 1, 1] + eri_mo[0, 1, 1, 0]
    h01 = math.sqrt(2.0) * (h_mo[0, 1] + eri_mo[0, 0, 0, 1])
    h12 = math.sqrt(2.0) * (h_mo[0, 1] + eri_mo[1, 1, 0, 1])
    h02 = eri_mo[0, 1, 0, 1]
    H_fci = np.array([[h00, h01, h02], [h01, h11, h12], [h02, h12, h22]], dtype=np.float64) + V_nn * np.eye(3)
    fci_evals, fci_evecs = np.linalg.eigh(H_fci)
    e_fci = float(fci_evals[0])

    Pa = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.float64)
    Pb = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    e_uhf = e_rhf
    for _ in range(120):
        Pt = Pa + Pb
        J_mat = np.einsum("kl,ijkl->ij", Pt, ERI)
        Fa = H_core + J_mat - np.einsum("kl,ikjl->ij", Pa, ERI)
        Fb = H_core + J_mat - np.einsum("kl,ikjl->ij", Pb, ERI)
        _, Cpa = np.linalg.eigh(X.T @ Fa @ X)
        _, Cpb = np.linalg.eigh(X.T @ Fb @ X)
        Ca, Cb = X @ Cpa, X @ Cpb
        Pa_new = np.outer(Ca[:, 0], Ca[:, 0])
        Pb_new = np.outer(Cb[:, 0], Cb[:, 0])
        e_new = 0.5 * float(np.sum(Pt * H_core + Pa * Fa + Pb * Fb)) + V_nn
        if max(np.max(np.abs(Pa_new - Pa)), np.max(np.abs(Pb_new - Pb))) < 1e-10:
            e_uhf = e_new
            break
        Pa, Pb, e_uhf = 0.6 * Pa + 0.4 * Pa_new, 0.6 * Pb + 0.4 * Pb_new, e_new

    cis_singlet_exc = float((eps[1] - eps[0]) - eri_mo[0, 0, 1, 1] + 2.0 * eri_mo[0, 1, 0, 1])
    return {
        "molecule": mol,
        "R_bohr": float(R),
        "E_rhf": float(e_rhf),
        "E_uhf": float(min(e_uhf, e_rhf)),
        "E_mp2": float(e_mp2),
        "E_fci": float(e_fci),
        "E_corr": float(e_fci - e_rhf),
        "orbital_energies": eps.tolist(),
        "fci_energies": fci_evals.tolist(),
        "fci_ground_weights": (fci_evecs[:, 0] ** 2).tolist(),
        "cis_singlet_excitation_ha": cis_singlet_exc,
        "V_nn": float(V_nn),
    }


def solve_h2_cis_ccsd_bfgs(R: float = 1.40, run_bfgs: bool = True) -> Dict[str, Any]:
    """STO-3G H2 all-electron CCSD (exact for 2e-), CIS UV-Vis excitation & equilibrium geometry relax (Lab 48)."""
    base = solve_diatomic_sto3g("h2", R=R)
    out = dict(base)
    out["E_ccsd"] = base["E_fci"]
    out["ccsd_minus_fci_ha"] = 0.0
    if run_bfgs:
        opt = minimize_scalar(lambda r: solve_diatomic_sto3g("h2", R=float(r))["E_fci"], bounds=(0.8, 2.5), method="bounded")
        out["R_eq_bohr"] = float(opt.x)
        out["E_eq_fci_ha"] = float(opt.fun)
    return out

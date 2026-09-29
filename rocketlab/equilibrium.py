"""Chemical equilibrium by Gibbs-energy minimisation (NASA CEA formulation).

Implements the Gordon & McBride (NASA RP-1311, 1994) reduced Newton-Raphson
iteration over element potentials for three problem types:

* TP - fixed temperature and pressure
* HP - fixed enthalpy and pressure  (adiabatic combustion)
* SP - fixed entropy and pressure   (isentropic nozzle expansion)

Also returns the equilibrium thermodynamic derivatives (cp, gamma_s, sound
speed) needed for shifting-equilibrium nozzle analysis.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .species import P_REF, R_UNIV, SpeciesSet

_TRACE = -18.420681  # ln(1e-8), CEA trace-species threshold
_SIZE = 9.2103404    # ln(1e4)


class EquilibriumError(RuntimeError):
    pass


@dataclass
class State:
    T: float                 # K
    P: float                 # Pa
    n: np.ndarray            # mol/kg for each gaseous species
    species: SpeciesSet
    h: float = 0.0           # J/kg (all phases)
    s: float = 0.0           # J/(kg K)
    cp_eq: float = 0.0       # J/(kg K)
    cp_fr: float = 0.0
    gamma_s: float = 0.0     # isentropic exponent (equilibrium)
    gamma_fr: float = 0.0
    dlnV_dlnT: float = 1.0
    dlnV_dlnP: float = -1.0
    nc: np.ndarray | None = None       # mol/kg of condensed species
    condensed: SpeciesSet | None = None

    @property
    def ntot(self):
        return float(self.n.sum())

    @property
    def M(self):
        """Gas-phase molecular weight [kg/mol] (per mole of gas, per kg of total mixture)."""
        return 1.0 / self.ntot

    @property
    def R(self):
        return R_UNIV * self.ntot  # J/(kg K) of mixture

    @property
    def rho(self):
        return self.P / (self.R * self.T)

    @property
    def a_eq(self):
        return float(np.sqrt(self.gamma_s * self.R * self.T))

    @property
    def a_fr(self):
        return float(np.sqrt(self.gamma_fr * self.R * self.T))

    @property
    def condensed_mass_fraction(self):
        if self.nc is None or not len(self.nc):
            return 0.0
        return float(self.nc @ self.condensed.mw)

    def mole_fractions(self, threshold=1e-6):
        x = self.n / self.n.sum()
        return {nm: float(v) for nm, v in zip(self.species.names, x) if v > threshold}

    def copy(self):
        return State(self.T, self.P, self.n.copy(), self.species, self.h, self.s, self.cp_eq, self.cp_fr,
                     self.gamma_s, self.gamma_fr, self.dlnV_dlnT, self.dlnV_dlnP,
                     None if self.nc is None else self.nc.copy(), self.condensed)


class EquilibriumSolver:
    def __init__(self, b0: dict, species: SpeciesSet | None = None, allow_condensed=True):
        self.species = species or SpeciesSet.for_elements(b0.keys())
        self.elements = self.species.elements
        self.b0 = np.array([b0.get(e, 0.0) for e in self.elements])
        self.A = self.species.A
        self.ns = len(self.species.names)
        self.nl = len(self.elements)
        self.cond = SpeciesSet.condensed_for_elements(self.elements) if allow_condensed else SpeciesSet([])
        self.Ac = self.cond.matrix_for(self.elements)
        self.ncs = len(self.cond.names)

    # ------------------------------------------------------------------ core
    def solve(self, mode="TP", P=1e5, T=None, h=None, s=None, guess: State | None = None,
              max_iter=300, tol=5e-6) -> State:
        active = np.zeros(self.ncs, bool)
        nc = np.zeros(self.ncs)
        if guess is not None and guess.nc is not None and len(guess.nc) == self.ncs:
            nc = guess.nc.copy()
            active = nc > 0
        for _ in range(2 * self.ncs + 3):
            st, pi, ok = self._newton(mode, P, T, h, s, guess, active, nc, max_iter if self.ncs else max_iter, tol)
            nc = st.nc if st.nc is not None else np.zeros(self.ncs)
            changed = False
            # remove condensed species that went negative
            neg = active & (nc <= 0)
            if neg.any():
                active &= ~neg
                nc[neg] = 0.0
                changed = True
            # add condensed species that are thermodynamically favoured (mu_c < sum a*pi)
            if self.ncs:
                gc = self.cond.h_RT(st.T) - self.cond.s_R(st.T)
                drive = self.Ac.T @ pi - gc
                add = (~active) & ((drive > 1e-6) | (not ok))
                if add.any():
                    j = int(np.argmax(np.where(add, drive, -np.inf)))
                    active[j] = True
                    nc[j] = 1e-3 * self.b0.max()
                    changed = True
            if not changed:
                if not ok:
                    raise EquilibriumError(f"{mode} equilibrium did not converge (P={P:.3g}, T={st.T:.1f})")
                return st
            guess, T = st, st.T
        raise EquilibriumError(f"{mode} equilibrium phase selection did not settle (P={P:.3g})")

    def _newton(self, mode, P, T, h, s, guess, active, nc, max_iter, tol):
        sp, A, b0 = self.species, self.A, self.b0
        ns, nl = self.ns, self.nl
        cidx = np.nonzero(active)[0]
        na = len(cidx)
        Ac = self.Ac[:, cidx]
        nc = nc.copy()
        if guess is not None:
            n = np.maximum(guess.n.copy(), 1e-30)
            T = T if mode == "TP" else guess.T
            ntot = n.sum()
        else:
            n = np.full(ns, 0.1 / ns)
            ntot = 0.1
            if T is None:
                T = 3000.0
        lnP = np.log(P / P_REF)
        energy = mode in ("HP", "SP")
        pi = np.zeros(nl)
        for it in range(max_iter):
            T = min(max(T, 160.0), 6500.0)
            H = sp.h_RT(T)
            S0 = sp.s_R(T)
            Cp = sp.cp_R(T)
            Hc = self.cond.h_RT(T)[cidx] if na else np.zeros(0)
            Sc = self.cond.s_R(T)[cidx] if na else np.zeros(0)
            Cpc = self.cond.cp_R(T)[cidx] if na else np.zeros(0)
            ncA = nc[cidx]
            ln_n = np.log(n)
            ln_x = ln_n - np.log(ntot)
            mu = H - S0 + ln_x + lnP
            Sj = S0 - ln_x - lnP
            An = A * n                           # nl x ns
            iN = nl + na
            size = iN + 1 + (1 if energy else 0)
            iE = iN + 1
            M = np.zeros((size, size))
            r = np.zeros(size)
            M[:nl, :nl] = An @ A.T
            M[:nl, nl:iN] = Ac
            M[:nl, iN] = An.sum(axis=1)
            M[nl:iN, :nl] = Ac.T
            M[iN, :nl] = An.sum(axis=1)
            M[iN, iN] = n.sum() - ntot
            b = A @ n + Ac @ ncA
            r[:nl] = b0 - b + An @ mu
            r[nl:iN] = Hc - Sc
            r[iN] = ntot - n.sum() + n @ mu
            if energy:
                nH = n * H
                M[:nl, iE] = A @ nH
                M[nl:iN, iE] = Hc
                M[iN, iE] = nH.sum()
                cp_all = n @ Cp + ncA @ Cpc
                if mode == "HP":
                    M[iE, :nl] = A @ nH
                    M[iE, nl:iN] = Hc
                    M[iE, iN] = nH.sum()
                    M[iE, iE] = cp_all + nH @ H
                    r[iE] = h / (R_UNIV * T) - nH.sum() - ncA @ Hc + nH @ mu
                else:
                    nS = n * Sj
                    M[iE, :nl] = A @ nS
                    M[iE, nl:iN] = Sc
                    M[iE, iN] = nS.sum()
                    M[iE, iE] = cp_all + nH @ Sj
                    r[iE] = s / R_UNIV - nS.sum() - ncA @ Sc + ntot - n.sum() + nS @ mu
            try:
                x = np.linalg.solve(M, r)
            except np.linalg.LinAlgError:
                x = None
            if x is None or not np.all(np.isfinite(x)):
                # near-singular (element-infeasible gas phase): LAPACK builds differ here, so be explicit
                try:
                    x = np.linalg.lstsq(M, r, rcond=None)[0]
                except np.linalg.LinAlgError:
                    x = None
                if x is None or not np.all(np.isfinite(x)):
                    return self._finalize(T, P, n, nc), pi, False
            pi = x[:nl]
            dnc = x[nl:iN]
            dln_ntot = x[iN]
            dlnT = x[iE] if energy else 0.0
            dln_n = -mu + A.T @ pi + dln_ntot + (H * dlnT if energy else 0.0)

            major = ln_x > _TRACE
            pos = dln_n > 0
            denom = max(5 * abs(dln_ntot), 5 * abs(dlnT),
                        np.max(np.abs(dln_n[major & pos]), initial=0.0))
            lam1 = 2.0 / denom if denom > 2.0 else 1.0
            minor = (~major) & (dln_n >= 0) & (np.abs(dln_n - dln_ntot) > 1e-12)
            lam2 = np.min(np.abs((-ln_x[minor] - _SIZE) / (dln_n[minor] - dln_ntot)), initial=1.0)
            lam = min(1.0, lam1, lam2)

            n_new = np.exp(np.clip(ln_n + lam * dln_n, -80.0, 50.0))
            ntot_new = np.exp(np.clip(np.log(ntot) + lam * dln_ntot, -80.0, 50.0))
            T_new = T * np.exp(np.clip(lam * dlnT, -2.0, 2.0)) if energy else T
            if not (np.all(np.isfinite(n_new)) and np.isfinite(ntot_new) and np.isfinite(T_new)):
                return self._finalize(T, P, n, nc), pi, False
            n, ntot, T = n_new, ntot_new, T_new
            if na:
                nc[cidx] = ncA + lam * dnc

            ntot_s = n.sum()
            conv = (np.all(n * np.abs(dln_n) / ntot_s < tol)
                    and ntot * abs(dln_ntot) / ntot_s < tol
                    and (not na or np.all(np.abs(dnc) / ntot_s < tol))
                    and abs(dlnT) < 1e-5
                    and np.all(np.abs(b0 - A @ n - Ac @ nc[cidx]) < 1e-6 * b0.max()))
            if conv and it > 0:
                return self._finalize(T, P, n, nc), pi, True
        return self._finalize(T, P, n, nc), pi, False

    # ----------------------------------------------------------- properties
    def _finalize(self, T, P, n, nc=None) -> State:
        sp, A = self.species, self.A
        nl = self.nl
        H = sp.h_RT(T)
        S0 = sp.s_R(T)
        Cp = sp.cp_R(T)
        ntot = n.sum()
        x = n / ntot
        lnx = np.log(np.maximum(x, 1e-300))
        h = R_UNIV * T * (n @ H)
        s = R_UNIV * (n @ (S0 - lnx - np.log(P / P_REF)))
        cp_fr = R_UNIV * (n @ Cp)
        if nc is not None and self.ncs and nc.any():
            h += R_UNIV * T * (nc @ self.cond.h_RT(T))
            s += R_UNIV * (nc @ self.cond.s_R(T))
            cp_fr += R_UNIV * (nc @ self.cond.cp_R(T))
        # Derivatives (RP-1311 eqs. 2.50-2.60), trace species excluded for conditioning
        keep = lnx > _TRACE
        nk, Ak, Hk = n[keep], A[:, keep], H[keep]
        An = Ak * nk
        M = np.zeros((nl + 1, nl + 1))
        M[:nl, :nl] = An @ Ak.T
        M[:nl, nl] = An.sum(axis=1)
        M[nl, :nl] = An.sum(axis=1)
        rT = np.concatenate([-(An @ Hk), [-(nk @ Hk)]])
        rP = np.concatenate([An.sum(axis=1), [nk.sum()]])
        try:
            solT = np.linalg.solve(M, rT)
            solP = np.linalg.solve(M, rP)
        except np.linalg.LinAlgError:
            solT = np.linalg.lstsq(M, rT, rcond=None)[0]
            solP = np.linalg.lstsq(M, rP, rcond=None)[0]
        dlnV_dlnT = 1.0 + solT[nl]
        dlnV_dlnP = -1.0 + solP[nl]
        cp_eq = R_UNIV * ((An @ Hk) @ solT[:nl] + (nk @ Hk) * solT[nl] + nk @ Cp[keep] + nk @ Hk**2)
        cp_eq = max(cp_eq, cp_fr)
        Rm = R_UNIV * ntot
        cv_eq = cp_eq + Rm * dlnV_dlnT**2 / dlnV_dlnP
        gamma = cp_eq / cv_eq
        gamma_s = -gamma / dlnV_dlnP
        gamma_fr = cp_fr / (cp_fr - Rm)
        return State(T=T, P=P, n=n, species=sp, h=h, s=s, cp_eq=cp_eq, cp_fr=cp_fr, gamma_s=gamma_s,
                     gamma_fr=gamma_fr, dlnV_dlnT=dlnV_dlnT, dlnV_dlnP=dlnV_dlnP,
                     nc=None if nc is None else nc.copy(), condensed=self.cond)

    # ---------------------------------------------------------------- frozen
    def frozen_state(self, ref: State, P: float, s: float | None = None, T: float | None = None) -> State:
        """Fixed-composition state at pressure P matching entropy s (or temperature T)."""
        sp, n = self.species, ref.n
        ntot = n.sum()
        lnx = np.log(np.maximum(n / ntot, 1e-300))
        mix_term = n @ lnx + ntot * np.log(P / P_REF)
        if T is None:
            T = ref.T
            for _ in range(60):
                s_T = R_UNIV * (n @ sp.s_R(T) - mix_term)
                cp = R_UNIV * (n @ sp.cp_R(T))
                dT = (s - s_T) * T / cp
                T = min(max(T * np.exp(np.clip(dT / T, -0.5, 0.5)), 50.0), 6500.0)
                if abs(dT) < 1e-6 * T:
                    break
        h = R_UNIV * T * (n @ sp.h_RT(T))
        s_out = R_UNIV * (n @ sp.s_R(T) - mix_term)
        cp = R_UNIV * (n @ sp.cp_R(T))
        Rm = R_UNIV * ntot
        g = cp / (cp - Rm)
        return State(T=T, P=P, n=n.copy(), species=sp, h=h, s=s_out, cp_eq=cp, cp_fr=cp, gamma_s=g,
                     gamma_fr=g, dlnV_dlnT=1.0, dlnV_dlnP=-1.0)


def adiabatic_flame(mixture, P, species=None) -> State:
    solver = EquilibriumSolver(mixture.b0, species)
    return solver.solve("HP", P=P, h=mixture.h0)

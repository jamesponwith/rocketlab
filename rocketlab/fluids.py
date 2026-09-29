"""Real-fluid coolant properties for regenerative cooling.

Peng-Robinson EOS (with Peneloux volume translation fitted to the storage
density) gives density and enthalpy through the trans-/super-critical region,
including the pseudo-critical cp spike that dominates methane and hydrogen
cooling behaviour.  Transport: dilute-gas power laws + Jossi-Stiel-Thodos /
Stiel-Thodos dense-fluid residuals (Poling, Prausnitz & O'Connell).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.optimize import brentq

from .species import R_UNIV, ideal_gas_cp

SQ2 = np.sqrt(2.0)


@dataclass(frozen=True)
class FluidSpec:
    name: str
    M: float            # kg/mol
    Tc: float
    Pc: float           # Pa
    omega: float
    rho_c: float        # kg/m^3
    mu0_300: float      # dilute viscosity at 300 K, Pa s
    mu_n: float
    k0_300: float       # dilute conductivity at 300 K, W/m/K
    k_n: float
    rho_ref: tuple      # (T, P, rho) used for volume translation
    cp0: object = None  # callable T -> J/mol/K (ideal gas); None -> NASA polynomial of `species`
    species: str | None = None
    liquid_visc: tuple | None = None   # (A, B): log10(mu[cP]) = A + B/T for liquids
    h_ref_T: float = 15.0
    T_decomp: float = 1e9  # coking / thermal-decomposition limit [K]


def _cp0_dodecane(T):
    return -9.328 + 1.149 * T - 6.347e-4 * T**2 + 1.359e-7 * T**3


COOLANTS = {
    "H2": FluidSpec("hydrogen", 2.016e-3, 33.19, 12.96e5, -0.219, 31.26, 8.9e-6, 0.68, 0.182, 0.80,
                    (22.0, 50e5, 71.0), species="H2"),
    "CH4": FluidSpec("methane", 16.043e-3, 190.56, 45.99e5, 0.011, 162.66, 1.11e-5, 0.85, 0.0343, 1.20,
                     (112.0, 50e5, 424.0), species="CH4", T_decomp=950.0),
    "RP1": FluidSpec("RP-1 (n-C12 surrogate)", 170.0e-3, 658.1, 18.17e5, 0.576, 226.5, 5.0e-6, 0.9, 0.013, 1.3,
                     (298.0, 50e5, 812.0), cp0=_cp0_dodecane, liquid_visc=(-1.853, 617.0), T_decomp=650.0),
}


class Fluid:
    def __init__(self, key):
        self.key = key
        f = self.spec = COOLANTS[key]
        self.M = f.M
        self.a0 = 0.45724 * R_UNIV**2 * f.Tc**2 / f.Pc
        self.b = 0.07780 * R_UNIV * f.Tc / f.Pc
        self.kappa = 0.37464 + 1.54226 * f.omega - 0.26992 * f.omega**2
        # ideal-gas enthalpy table
        self._Tg = np.linspace(f.h_ref_T, 2500.0, 2000)
        cp = np.array([self.cp0(T) for T in self._Tg])
        self._hg = np.concatenate([[0.0], np.cumsum(0.5 * (cp[1:] + cp[:-1]) * np.diff(self._Tg))])
        self.c_shift = 0.0
        Tr, Pr_, rr = f.rho_ref
        self.c_shift = self._v_pr(Tr, Pr_) - self.M / rr

    def cp0(self, T):
        if self.spec.cp0 is not None:
            return self.spec.cp0(max(T, 200.0))
        Tl = max(T, 200.0)
        cp = ideal_gas_cp(self.spec.species, Tl)
        if self.spec.species == "H2" and T < 200.0:   # rotational freeze-out of normal H2
            cp = R_UNIV * (2.5 + (cp / R_UNIV - 2.5) * max(T - 20.0, 0.0) / 180.0)
        return cp

    # --- PR EOS -----------------------------------------------------------
    def _alpha(self, T):
        return (1 + self.kappa * (1 - np.sqrt(T / self.spec.Tc))) ** 2

    def _Z(self, T, P):
        a = self.a0 * self._alpha(T)
        A = a * P / (R_UNIV * T) ** 2
        B = self.b * P / (R_UNIV * T)
        roots = np.roots([1.0, -(1 - B), A - 3 * B**2 - 2 * B, -(A * B - B**2 - B**3)])
        roots = np.real(roots[np.abs(np.imag(roots)) < 1e-9])
        roots = roots[roots > B]
        if len(roots) == 1:
            return float(roots[0]), A, B
        # choose phase with lowest fugacity (Gibbs energy)
        def lnphi(Z):
            return Z - 1 - np.log(Z - B) - A / (2 * SQ2 * B) * np.log((Z + (1 + SQ2) * B) / (Z + (1 - SQ2) * B))
        Z = min(roots, key=lnphi)
        return float(Z), A, B

    def _v_pr(self, T, P):
        Z, _, _ = self._Z(T, P)
        return Z * R_UNIV * T / P

    def density(self, T, P):
        return self.M / (self._v_pr(T, P) - self.c_shift)

    def enthalpy(self, T, P):
        """Specific enthalpy [J/kg] relative to ideal gas at h_ref_T."""
        Z, A, B = self._Z(T, P)
        Tc = self.spec.Tc
        al = self._alpha(T)
        a = self.a0 * al
        dadT = -self.a0 * self.kappa * np.sqrt(al / (T * Tc))
        dep = R_UNIV * T * (Z - 1) + (T * dadT - a) / (2 * SQ2 * self.b) * np.log(
            (Z + (1 + SQ2) * B) / (Z + (1 - SQ2) * B))
        hig = np.interp(T, self._Tg, self._hg)
        return (hig + dep - P * self.c_shift) / self.M

    def cp(self, T, P):
        dT = max(0.05, 1e-3 * T)
        return (self.enthalpy(T + dT, P) - self.enthalpy(T - dT, P)) / (2 * dT)

    def T_from_h(self, h, P, T_guess=None):
        lo, hi = self.spec.h_ref_T + 1.0, 2400.0
        return brentq(lambda T: self.enthalpy(T, P) - h, lo, hi, xtol=1e-4)

    # --- transport ---------------------------------------------------------
    def viscosity(self, T, P):
        f = self.spec
        rho = self.density(T, P)
        if f.liquid_visc and T < 0.9 * f.Tc:
            A, B = f.liquid_visc
            return 1e-3 * 10 ** (A + B / T)
        mu0 = f.mu0_300 * (T / 300.0) ** f.mu_n
        rr = min(rho / f.rho_c, 3.0)
        xi = f.Tc ** (1 / 6) / ((f.M * 1e3) ** 0.5 * (f.Pc / 101325.0) ** (2 / 3))
        poly = 0.1023 + 0.023364 * rr + 0.058533 * rr**2 - 0.040758 * rr**3 + 0.0093324 * rr**4
        return mu0 + max(poly**4 - 1e-4, 0.0) / xi * 1e-3

    def conductivity(self, T, P):
        f = self.spec
        rho = self.density(T, P)
        if f.liquid_visc and T < 0.9 * f.Tc:
            return max(0.135 - 1.6e-4 * (T - 300.0), 0.06)
        k0 = f.k0_300 * (T / 300.0) ** f.k_n
        rr = min(rho / f.rho_c, 2.8)
        Zc = f.Pc * f.M / (f.rho_c * R_UNIV * f.Tc)
        gam = 210.0 * (f.Tc * (f.M * 1e3) ** 3 / (f.Pc / 1e5) ** 4) ** (1 / 6)
        if rr < 0.5:
            res = 1.22e-2 * (np.exp(0.535 * rr) - 1)
        elif rr < 2.0:
            res = 1.14e-2 * (np.exp(0.67 * rr) - 1.069)
        else:
            res = 2.60e-3 * (np.exp(1.155 * rr) + 2.016)
        return k0 + res / (gam * Zc**5)

    def props(self, T, P):
        mu, k, cp = self.viscosity(T, P), self.conductivity(T, P), self.cp(T, P)
        return dict(rho=self.density(T, P), cp=cp, mu=mu, k=k, Pr=mu * cp / k)


class FluidTable:
    """Tabulated (T, ln P) property surface of a Fluid for fast repeated evaluation."""

    def __init__(self, fl: Fluid, nT=260, nP=36):
        import hashlib
        import os
        from pathlib import Path
        self.fl, self.spec, self.M, self.key = fl, fl.spec, fl.M, fl.key
        Tmin = fl.spec.h_ref_T + 2.0
        self.T = np.concatenate([np.linspace(Tmin, 1.6 * fl.spec.Tc, int(nT * 0.6)),
                                 np.linspace(1.6 * fl.spec.Tc + 1.0, 1600.0, nT - int(nT * 0.6))])
        self.lnP = np.linspace(np.log(3e5), np.log(1500e5), nP)
        tag = hashlib.md5(f"v4|{fl.key}|{nT}|{nP}|{Tmin}|{fl.spec.Tc}".encode()).hexdigest()[:10]
        cache = Path(os.environ.get("ROCKETLAB_CACHE", Path.home() / ".cache" / "rocketlab")) / f"fluid_{fl.key}_{tag}.npz"
        if cache.exists():
            d = np.load(cache)
            tab = d["tab"]
        else:
            tab = np.zeros((5, len(self.T), nP))
            for j, lp in enumerate(self.lnP):
                P = np.exp(lp)
                for i, T in enumerate(self.T):
                    tab[:, i, j] = (fl.density(T, P), fl.enthalpy(T, P), fl.cp(T, P), fl.viscosity(T, P),
                                    fl.conductivity(T, P))
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache, tab=tab)
        self.tab = tab
        # log-transformed property planes: rho, h, cp, mu, k  -> shape (5, nT, nP)
        self.V = np.stack([np.log(tab[0]), tab[1], np.log(tab[2]), np.log(tab[3]), np.log(tab[4])])
        self.dlp = self.lnP[1] - self.lnP[0]

    def _pw(self, P):
        x = (np.log(P) - self.lnP[0]) / self.dlp
        j = int(np.clip(np.floor(x), 0, len(self.lnP) - 2))
        return j, float(np.clip(x - j, -0.5, 1.5))

    def _q(self, T, P):
        j, w = self._pw(P)
        i = int(np.clip(np.searchsorted(self.T, T) - 1, 0, len(self.T) - 2))
        u = (T - self.T[i]) / (self.T[i + 1] - self.T[i])
        V = self.V
        a = V[:, i, j] * (1 - w) + V[:, i, j + 1] * w
        b = V[:, i + 1, j] * (1 - w) + V[:, i + 1, j + 1] * w
        return a * (1 - u) + b * u

    def props(self, T, P):
        v = self._q(T, P)
        rho, h, cp, mu, k = np.exp(v[0]), v[1], np.exp(v[2]), np.exp(v[3]), np.exp(v[4])
        return dict(rho=rho, cp=cp, mu=mu, k=k, Pr=mu * cp / k, h=h)

    def density(self, T, P):
        return float(np.exp(self._q(T, P)[0]))

    def enthalpy(self, T, P):
        return float(self._q(T, P)[1])

    def cp(self, T, P):
        return float(np.exp(self._q(T, P)[2]))

    def cp0(self, T):
        return self.fl.cp0(T)

    def T_from_h(self, h, P, T_guess=None):
        j, w = self._pw(P)
        hs = self.V[1, :, j] * (1 - w) + self.V[1, :, j + 1] * w
        return float(np.interp(h, hs, self.T))


@lru_cache(maxsize=None)
def fluid(key, tabulated=True):
    fl = Fluid(key)
    return FluidTable(fl) if tabulated else fl

"""Ideal rocket performance (infinite-area combustor), CEA 'rocket' problem equivalent.

Chamber: HP equilibrium at Pc.  Nozzle: isentropic expansion under shifting
equilibrium or frozen composition.  Throat located where u = a (equilibrium
sound speed for shifting flow), exit located by area ratio via mass-flux ratio.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from scipy.optimize import brentq

from . import propellants as pr
from .equilibrium import EquilibriumSolver, State

G0 = 9.80665


@dataclass
class Station:
    name: str
    P: float
    T: float
    rho: float
    u: float
    a: float
    M_mol: float        # kg/mol
    gamma: float
    cp: float
    h: float
    area_ratio: float
    composition: dict = field(default_factory=dict)

    @property
    def mach(self):
        return self.u / self.a if self.a > 0 else 0.0


@dataclass
class Performance:
    ox: str
    fuel: str
    of: float
    pc: float
    eps: float
    flow: str
    chamber: Station
    throat: Station
    exit: Station
    cstar: float
    isp_vac: float        # s
    cf_vac: float
    pe: float

    def isp_at(self, pa: float) -> float:
        """Ideal specific impulse at ambient pressure pa [Pa] (no separation)."""
        return self.isp_vac - pa * self.eps * self.cstar / (self.pc * G0)

    def cf_at(self, pa: float) -> float:
        return self.cf_vac - pa * self.eps / self.pc


def _station(name, st: State, h0, mdot_flux_ref, shifting=True) -> Station:
    u = np.sqrt(max(2.0 * (h0 - st.h), 0.0))
    a = st.a_eq if shifting else st.a_fr
    g = st.gamma_s if shifting else st.gamma_fr
    flux = st.rho * u
    ar = mdot_flux_ref / flux if (mdot_flux_ref and flux > 0) else (np.inf if name == "chamber" else 1.0)
    return Station(name, st.P, st.T, st.rho, u, a, st.M, g, st.cp_eq if shifting else st.cp_fr, st.h, ar,
                   st.mole_fractions(1e-5))


def mach_from_area(eps, g, supersonic=True):
    """Invert the isentropic area-Mach relation."""
    def f(M):
        return (1 / M) * ((2 / (g + 1)) * (1 + (g - 1) / 2 * M * M)) ** ((g + 1) / (2 * (g - 1))) - eps
    if eps <= 1.0:
        return 1.0
    return brentq(f, 1.0 + 1e-9, 200.0) if supersonic else brentq(f, 1e-9, 1.0 - 1e-12)


_M_SUP = np.concatenate([np.linspace(1.0, 3.0, 800)[1:], np.linspace(3.0, 30.0, 1200)[1:]])
_M_SUB = np.linspace(1e-3, 1.0, 1000)[:-1]


def _area(M, g):
    return (1 / M) * ((2 / (g + 1)) * (1 + (g - 1) / 2 * M * M)) ** ((g + 1) / (2 * (g - 1)))


def mach_from_area_vec(eps, g, supersonic):
    """Vectorised area-Mach inversion by table interpolation (accuracy ~1e-5)."""
    eps = np.asarray(eps, float)
    sup = np.broadcast_to(np.asarray(supersonic, bool), eps.shape)
    out = np.ones_like(eps)
    As = _area(_M_SUP, g)
    Ab = _area(_M_SUB, g)[::-1]
    m = (eps > 1.0) & sup
    out[m] = np.interp(np.log(eps[m]), np.log(As), _M_SUP)
    m2 = (eps > 1.0) & ~sup
    out[m2] = np.interp(np.log(eps[m2]), np.log(Ab), _M_SUB[::-1])
    return out


def pressure_ratio_from_area(eps, g, supersonic=True):
    M = mach_from_area(eps, g, supersonic)
    return (1 + (g - 1) / 2 * M * M) ** (-g / (g - 1))


class RocketProblem:
    """Solves chamber, throat and exit states for one propellant combination / O/F / Pc."""

    def __init__(self, ox: str, fuel: str, of: float, pc: float, h_ox=None, h_fuel=None):
        self.ox, self.fuel, self.of, self.pc = ox, fuel, of, pc
        self.mixture = pr.mix(pr.get(ox), pr.get(fuel), of, h_ox, h_fuel)
        self.solver = EquilibriumSolver(self.mixture.b0)
        self.chamber = self.solver.solve("HP", P=pc, h=self.mixture.h0)
        self.h0 = self.mixture.h0
        self._throat = {}

    def expand(self, P, flow="shifting", guess=None, frozen_ref=None) -> State:
        s = self.chamber.s
        if flow == "shifting":
            return self.solver.solve("SP", P=P, s=s, guess=guess or self.chamber)
        ref = frozen_ref or self.chamber
        return self.solver.frozen_state(ref, P, s=s)

    def throat(self, flow="shifting"):
        if flow in self._throat:
            return self._throat[flow]
        ch = self.chamber
        g = ch.gamma_s if flow == "shifting" else ch.gamma_fr
        cache = {"st": ch}

        def resid(lnp):
            st = self.expand(np.exp(lnp), flow, guess=cache["st"])
            cache["st"] = st
            u2 = 2.0 * (self.h0 - st.h)
            a2 = (st.a_eq if flow == "shifting" else st.a_fr) ** 2
            return (u2 - a2) / a2

        p_guess = self.pc / ((g + 1) / 2) ** (g / (g - 1))
        lo, hi = np.log(p_guess * 0.8), np.log(p_guess * 1.2)
        lnp = brentq(resid, lo, hi, xtol=1e-9)
        st = self.expand(np.exp(lnp), flow, guess=cache["st"])
        self._throat[flow] = st
        return st

    def exit_state(self, eps, flow="shifting", supersonic=True):
        th = self.throat(flow)
        flux_t = th.rho * np.sqrt(2 * (self.h0 - th.h))
        cache = {"st": th}

        def resid(lnp):
            st = self.expand(np.exp(lnp), flow, guess=cache["st"])
            cache["st"] = st
            flux = st.rho * np.sqrt(max(2 * (self.h0 - st.h), 1e-12))
            return np.log(flux_t / flux) - np.log(eps)

        g = th.gamma_s if flow == "shifting" else th.gamma_fr
        if supersonic:
            pe_est = self.pc * pressure_ratio_from_area(eps, g)
            lo, hi = np.log(pe_est / 3.0), np.log(min(pe_est * 3.0, th.P * 0.999))
            while resid(lo) < 0 and lo > np.log(th.P * 1e-9):
                lo -= 1.0
        else:
            lo, hi = np.log(th.P * 1.001), np.log(self.pc * 0.99999)
        lnp = brentq(resid, lo, hi, xtol=1e-10)
        return self.expand(np.exp(lnp), flow, guess=cache["st"])

    def exit_at_pressure(self, pe, flow="shifting"):
        return self.expand(pe, flow, guess=self.throat(flow))

    def performance(self, eps=None, pe=None, flow="shifting") -> Performance:
        th = self.throat(flow)
        ex = self.exit_state(eps, flow) if eps is not None else self.exit_at_pressure(pe, flow)
        sh = flow == "shifting"
        u_t = np.sqrt(2 * (self.h0 - th.h))
        flux_t = th.rho * u_t
        cstar = self.pc / flux_t
        u_e = np.sqrt(2 * (self.h0 - ex.h))
        eps_act = flux_t / (ex.rho * u_e)
        isp_vac = (u_e + ex.P / (ex.rho * u_e)) / G0
        ch = _station("chamber", self.chamber, self.h0, None, sh)
        return Performance(self.ox, self.fuel, self.of, self.pc, eps_act, flow, ch,
                           _station("throat", th, self.h0, flux_t, sh), _station("exit", ex, self.h0, flux_t, sh),
                           cstar, isp_vac, isp_vac * G0 / cstar, ex.P)


@lru_cache(maxsize=4096)
def rocket(ox, fuel, of, pc, eps=None, pe=None, flow="shifting") -> Performance:
    return RocketProblem(ox, fuel, float(of), float(pc)).performance(eps=eps, pe=pe, flow=flow)


def optimum_of(ox, fuel, pc, eps, flow="shifting", bounds=None):
    """Mixture ratio maximising vacuum Isp."""
    from scipy.optimize import minimize_scalar
    stoich = pr.stoichiometric_of(pr.get(ox), pr.get(fuel))
    lo, hi = bounds or (0.35 * stoich, 1.05 * stoich)
    r = minimize_scalar(lambda of: -rocket(ox, fuel, round(of, 4), pc, eps, None, flow).isp_vac,
                        bounds=(lo, hi), method="bounded", options={"xatol": 1e-3})
    return r.x, -r.fun

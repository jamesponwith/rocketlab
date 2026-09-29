"""Detonation thermodynamics and rotating detonation rocket engine (RDRE) model.

Chapman-Jouguet state: minimum-wave-speed solution of the Rayleigh line /
equilibrium Hugoniot (Fickett & Davis; SDToolbox approach) using the Gibbs
solver for the products.

Pressure-gain model: a detonation raises total pressure while producing less
entropy than constant-pressure (deflagrative) combustion of the same
reactants.  Since nozzle work depends on (h0, s) of the products, the RDRE is
thermodynamically equivalent to a conventional chamber at an *equivalent
available pressure* P_eq where s_HP(P_eq) = s_target.  The ideal limit is
s_target = s_CJ (Fickett-Jacobs cycle); real engines recover only a fraction
eta_pg of that entropy advantage (mixing, deflagration losses, oblique shocks,
injector back-flow).  ln(P_eq/p1) = eta_pg * ln(PGR_ideal).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from . import propellants as pr
from .equilibrium import EquilibriumSolver
from .species import R_UNIV


@dataclass
class CJState:
    D: float        # detonation velocity m/s
    P: float        # Pa
    T: float        # K
    rho: float
    p_ratio: float
    s: float        # J/kg/K
    s_hp: float     # entropy of constant-pressure combustion at p1
    h0: float
    pgr_ideal: float   # ideal equivalent-pressure gain P_eq/p1
    M_mol: float


def _reactant_state(ox, fuel, of, T1):
    o, f = pr.get(ox), pr.get(fuel)
    m = pr.mix(o, f, of)
    wo = of / (1 + of)
    n1 = wo / o.mw + (1 - wo) / f.mw   # mol/kg of reactant gas
    return m, n1


@lru_cache(maxsize=2048)
def cj_state(ox, fuel, of, p1, T1=300.0) -> CJState:
    o, f = pr.get(ox), pr.get(fuel)
    if not (o.gaseous and f.gaseous):
        raise ValueError("RDRE model requires gaseous reactants (use GOX/GH2/GCH4 after regen gasification)")
    m, n1 = _reactant_state(ox, fuel, of, T1)
    solver = EquilibriumSolver(m.b0, allow_condensed=False)
    v1 = n1 * R_UNIV * T1 / p1
    h1 = m.h0
    cache = {"st": solver.solve("HP", P=p1 * 15, h=h1)}

    def hugoniot_state(p2):
        def res(T2):
            st = solver.solve("TP", P=p2, T=T2, guess=cache["st"])
            cache["st"] = st
            v2 = 1.0 / st.rho
            return st.h - h1 - 0.5 * (p2 - p1) * (v1 + v2)
        T2 = brentq(res, 1200.0, 6400.0, xtol=0.05)
        return solver.solve("TP", P=p2, T=T2, guess=cache["st"])

    def wave_speed(lnr):
        p2 = p1 * np.exp(lnr)
        st = hugoniot_state(p2)
        v2 = 1.0 / st.rho
        if v2 >= v1:
            return 1e9
        return v1 * np.sqrt((p2 - p1) / (v1 - v2))

    r = minimize_scalar(wave_speed, bounds=(np.log(4.0), np.log(80.0)), method="bounded",
                        options={"xatol": 1e-5})
    p2 = p1 * np.exp(r.x)
    st = hugoniot_state(p2)
    hp = solver.solve("HP", P=p1, h=h1)
    # equivalent pressure: HP state (same h0) whose entropy equals s_CJ
    lnpeq = brentq(lambda lp: solver.solve("HP", P=p1 * np.exp(lp), h=h1, guess=hp).s - st.s, 0.0, np.log(200.0))
    return CJState(D=float(r.fun), P=p2, T=st.T, rho=st.rho, p_ratio=p2 / p1, s=st.s, s_hp=hp.s, h0=h1,
                   pgr_ideal=float(np.exp(lnpeq)), M_mol=st.M)


def equivalent_pressure(ox, fuel, of, p1, eta_pg=0.35, T1=300.0):
    """Equivalent available chamber pressure of an RDRE with fill pressure p1.

    eta_pg = 0 -> deflagration (no gain); 1 -> ideal Fickett-Jacobs limit.
    Default 0.35 reflects the best 2024-2026 RDRE test data (pressure gain
    demonstrated in the lab, but well below ideal).
    """
    cj = cj_state(ox, fuel, round(float(of), 3), float(p1), T1)
    return p1 * cj.pgr_ideal ** eta_pg, cj

"""Stage-level figure of merit: couples engine performance, mass and propellant density.

The 'most optimal engine' only makes sense in a vehicle context: a
high-Isp hydrogen engine pays in tank volume, a heavy high-Pc engine pays in
dry mass, a vacuum-optimised nozzle pays in sea-level separation.  This
module converts an EngineResult into stage delta-v (or payload) for a
specified stage.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from . import propellants as pr
from .engine import PA_SL, EngineResult
from .performance import G0

# Booster ascent: ambient pressure samples (fraction of SL) weighted by burn-time fraction
ASCENT_PA = np.array([1.0, 0.8, 0.6, 0.42, 0.28, 0.17, 0.09, 0.04, 0.015, 0.004, 0.0])
ASCENT_W = np.array([0.06, 0.07, 0.08, 0.09, 0.10, 0.10, 0.11, 0.11, 0.10, 0.09, 0.09])
ASCENT_W = ASCENT_W / ASCENT_W.sum()


@dataclass
class StageSpec:
    kind: str = "booster"            # 'booster' | 'upper' | 'lander'
    propellant_mass: float = 400e3   # kg
    payload_mass: float = 120e3      # kg carried above this stage (upper stages + payload)
    twr_min: float = 1.35            # initial thrust/weight at ignition (local gravity g_ref)
    g_ref: float = G0                # 1.62 for lunar lander
    tank_k: float = 14.0             # kg per m^3 of tank volume (structure, insulation, bulkheads)
    tank_k_lh2: float = 22.0         # hydrogen tanks: insulation + low density
    other_dry_fraction: float = 0.03 # avionics, interstage, landing gear, ... of propellant mass
    dv_required: float | None = None # for payload objective [m/s]
    reserve_isp_loss: float = 0.0    # extra fractional Isp loss (e.g. throttling)
    min_throttle: float = 0.6        # booster deep-throttle point that must not separate at sea level


@dataclass
class StageResult:
    isp_eff: float
    n_engines: float
    engine_mass: float
    tank_mass: float
    dry_mass: float
    gross_mass: float
    dv: float
    payload_for_dv: float | None
    tank_volume: float
    separation_margin: float


def trajectory_isp(res: EngineResult, spec: StageSpec) -> float:
    if spec.kind == "booster":
        return float(sum(w * res.isp_at(pa * PA_SL) for pa, w in zip(ASCENT_PA, ASCENT_W)))
    return res.isp_vac


def stage_performance(res: EngineResult, spec: StageSpec) -> StageResult:
    d = res.design
    o, f = pr.get(d.ox), pr.get(d.fuel)
    mp = spec.propellant_mass
    mo = mp * d.of / (1 + d.of)
    mf = mp - mo
    V = mo / o.density + mf / f.density
    k_f = spec.tank_k_lh2 if d.fuel == "LH2" else spec.tank_k
    tank_p = res.cycle.tank_p
    # thin-wall pressure vessel term (Al-Li, sigma 450 MPa, SF 1.4): scales with tank pressure
    press = 1.5 * 1.4 * tank_p * 2700.0 / 450e6
    m_tank = (mo / o.density) * (spec.tank_k + press) + (mf / f.density) * (k_f + press)
    other = spec.other_dry_fraction * mp
    F = res.thrust_sl if spec.kind == "booster" else res.thrust_vac
    m_eng = res.mass.total
    g = spec.g_ref
    denom = F - spec.twr_min * g * m_eng
    fixed = mp + m_tank + other + spec.payload_mass
    if denom <= 0:
        n = np.inf
    else:
        n = spec.twr_min * g * fixed / denom
    n = max(n, 1e-3)
    m_engines = n * m_eng
    dry = m_tank + other + m_engines
    m0 = fixed + m_engines
    isp = trajectory_isp(res, spec) * (1 - spec.reserve_isp_loss)
    dv = isp * G0 * np.log(m0 / (m0 - mp)) if np.isfinite(m0) else 0.0

    payload = None
    if spec.dv_required:
        def resid(pl):
            fx = mp + m_tank + other + pl
            nn = spec.twr_min * g * fx / denom if denom > 0 else np.inf
            mm0 = fx + nn * m_eng
            return isp * G0 * np.log(mm0 / (mm0 - mp)) - spec.dv_required
        try:
            payload = brentq(resid, 0.0, 50 * mp) if resid(0.0) > 0 else 0.0
        except ValueError:
            payload = 0.0
    # Schmucker margin: >1 means the exit pressure exceeds the separation pressure at sea level
    sep_margin = res.pe / res.p_sep_sl if (spec.kind == "booster" and res.p_sep_sl > 0) else 10.0
    return StageResult(isp, n, m_engines, m_tank, dry, m0, float(dv), payload, V, sep_margin)

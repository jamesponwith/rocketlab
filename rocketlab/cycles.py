"""Engine power-cycle analysis: turbopump power balance for all major cycles.

Cycles
------
pressure_fed   tanks supply injection pressure directly (tank-mass penalty)
electric       battery + motor driven pumps (Rutherford-class)
gas_generator  open cycle, fuel-rich GG drives turbine, exhaust dumped (Isp penalty)
expander       closed cycle, regen-heated fuel drives turbine (heat-transfer limited)
fr_staged      fuel-rich staged combustion (RS-25 / RD-0120)
or_staged      oxidiser-rich staged combustion (RD-180 / NK-33)
ffsc           full-flow staged combustion: FR + OR preburners (Raptor-class)

Preburner / GG gas properties come from the equilibrium solver at the
mixture ratio that hits the turbine inlet temperature limit.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from scipy.optimize import brentq

from . import propellants as pr
from .equilibrium import EquilibriumSolver
from .fluids import fluid
from .species import R_UNIV

G0 = 9.80665
CYCLES = ("pressure_fed", "electric", "gas_generator", "expander", "fr_staged", "or_staged", "ffsc")

CYCLE_INFO = {
    "pressure_fed": "Tank pressure feeds the chamber; simplest, heavy tanks, low Pc",
    "electric": "Battery-driven electric pumps; closed cycle, battery mass scales with burn time",
    "gas_generator": "Open GG cycle; robust, 1-3% Isp lost to turbine exhaust",
    "expander": "Closed expander; regen heat drives turbine; Pc limited by heat pickup",
    "fr_staged": "Fuel-rich staged combustion; closed, high Pc (RS-25)",
    "or_staged": "Oxidiser-rich staged combustion; closed, very high Pc for hydrocarbons (RD-180)",
    "ffsc": "Full-flow staged combustion; both preburners, lowest turbine temps for a given Pc (Raptor)",
}


@dataclass
class CycleInputs:
    ox: str
    fuel: str
    pc: float
    mdot_ox: float
    mdot_fuel: float
    dp_cool: float = 0.0              # regen jacket pressure drop [Pa]
    coolant_T_out: float = 300.0      # regen outlet temperature [K] (expander)
    coolant_h_gain: float = 0.0       # J/kg picked up in jacket (expander)
    inj_dp_frac: float = 0.15         # liquid injector drop / Pc
    gas_inj_dp_frac: float = 0.10     # hot-gas (turbine exhaust) injector drop / Pc
    pb_inj_dp_frac: float = 0.10      # preburner injector drop / p_preburner
    line_dp_frac: float = 0.03
    eta_pump: float = 0.78
    eta_turb: float = 0.78
    T_turb_fr: float = 1000.0         # fuel-rich turbine inlet limit
    T_turb_or: float = 800.0          # ox-rich turbine inlet limit (modern oxidation-resistant superalloys)
    tank_p: float = 3e5
    burn_time: float = 200.0          # s (electric-pump battery sizing)
    battery_wh_kg: float = 300.0
    battery_w_kg: float = 6000.0
    motor_w_kg: float = 8000.0


@dataclass
class CycleResult:
    cycle: str
    feasible: bool
    pump_power_ox: float = 0.0        # W
    pump_power_fuel: float = 0.0
    p_pump_ox: float = 0.0            # pump discharge pressure [Pa]
    p_pump_fuel: float = 0.0
    turbine_pr: dict = field(default_factory=dict)
    turbine_T: dict = field(default_factory=dict)
    turbine_mdot: dict = field(default_factory=dict)
    mdot_dump: float = 0.0            # open-cycle turbine exhaust flow [kg/s]
    isp_dump: float = 0.0             # s, of dumped flow
    tank_p: float = 3e5
    power_mass: float = 0.0           # turbopump / motor / battery mass [kg]
    notes: list = field(default_factory=list)

    @property
    def shaft_power(self):
        return self.pump_power_ox + self.pump_power_fuel


def pump_power(mdot, dp, rho, eta):
    return mdot * max(dp, 0.0) / (rho * eta)


def turbopump_mass(power_w):
    """Empirical turbopump mass [kg] vs shaft power (fit to RS-25, RD-180, Merlin, RL10)."""
    return 18.0 * (max(power_w, 1e3) / 1e6) ** 0.62 + 3.0


def turbine_specific_work(cp, gamma, T_in, pr_, eta):
    return eta * cp * T_in * (1 - pr_ ** (-(gamma - 1) / gamma))


def preburner_gas(ox, fuel, T_target, p, rich):
    """Preburner gas at T_target; pressure dependence is weak so it is quantised for caching."""
    return _preburner_gas(ox, fuel, round(float(T_target), 0), 150e5, rich)


@lru_cache(maxsize=512)
def _preburner_gas(ox, fuel, T_target, p, rich):
    """Mixture ratio and (cp, gamma, T) of preburner gas at target temperature.

    rich: 'fuel' or 'ox'.  Returns (of, cp, gamma, T, M).
    """
    o, f = pr.get(ox), pr.get(fuel)
    st = pr.stoichiometric_of(o, f)

    def T_of(of):
        m = pr.mix(o, f, of)
        return EquilibriumSolver(m.b0, allow_condensed=(rich == "fuel")).solve("HP", P=p, h=m.h0, T=1200.0)

    # walk away from stoichiometric until the flame temperature drops below target
    step = 0.8 if rich == "fuel" else 1.25
    a = st * (0.9 if rich == "fuel" else 1.1)
    Ta = T_of(a).T
    b = a
    for _ in range(80):
        b = a * step
        try:
            Tb = T_of(b).T
        except Exception:
            break
        if Tb < T_target:
            break
        a, Ta = b, Tb
    of = brentq(lambda x: T_of(x).T - T_target, a, b, xtol=1e-6 * st)
    s = T_of(of)
    cp = s.cp_fr  # turbine expansion is effectively frozen
    g = cp / (cp - s.R)
    return of, cp, g, s.T, s.M


def _dump_isp(cp, gamma, T_in, pr_, eta, p_out):
    """Isp of turbine exhaust expanded through a dedicated vacuum-optimised dump nozzle (~20:1 pressure)."""
    T_out = T_in - turbine_specific_work(cp, gamma, T_in, pr_, eta) / cp
    v = np.sqrt(2 * cp * T_out * (1 - (1 / 40.0) ** ((gamma - 1) / gamma)))
    return v / G0


def analyze_cycle(cycle: str, ci: CycleInputs) -> CycleResult:
    o, f = pr.get(ci.ox), pr.get(ci.fuel)
    pc = ci.pc
    p_inj = pc * (1 + ci.inj_dp_frac)
    lines = pc * ci.line_dp_frac
    res = CycleResult(cycle, True)
    rho_o, rho_f = o.density, f.density

    if cycle == "pressure_fed":
        res.tank_p = max(p_inj + lines, p_inj + lines + ci.dp_cool)
        res.p_pump_ox = res.p_pump_fuel = res.tank_p
        if pc > 40e5:
            res.notes.append("pressure-fed above 40 bar gives prohibitive tank mass")
        return res

    if cycle == "electric":
        res.p_pump_ox = p_inj + lines - ci.tank_p
        res.p_pump_fuel = p_inj + lines + ci.dp_cool - ci.tank_p
        res.pump_power_ox = pump_power(ci.mdot_ox, res.p_pump_ox, rho_o, ci.eta_pump)
        res.pump_power_fuel = pump_power(ci.mdot_fuel, res.p_pump_fuel, rho_f, ci.eta_pump)
        P = res.shaft_power / 0.92  # motor+inverter efficiency
        batt = max(P / ci.battery_w_kg, P * ci.burn_time / 3600.0 / ci.battery_wh_kg)
        res.power_mass = batt + P / ci.motor_w_kg + 2 * turbopump_mass(res.shaft_power) * 0.5
        res.notes.append(f"battery {batt:.0f} kg for {ci.burn_time:.0f} s burn")
        return res

    if cycle == "gas_generator":
        of_gg, cp, g, T, _ = preburner_gas(ci.ox, ci.fuel, ci.T_turb_fr, pc, "fuel")
        p_t_in = pc * 0.9
        p_t_out = 2.5e5
        pr_t = p_t_in / p_t_out
        w_t = turbine_specific_work(cp, g, T, pr_t, ci.eta_turb)
        dp_o = p_inj + lines - ci.tank_p
        dp_f = p_inj + lines + ci.dp_cool - ci.tank_p
        # GG flow is drawn from the same pumps: solve mdot_gg = P_pumps(total)/w_t
        mgg = 0.0
        for _ in range(50):
            mo = ci.mdot_ox + mgg * of_gg / (1 + of_gg)
            mf = ci.mdot_fuel + mgg / (1 + of_gg)
            Pp_o = pump_power(mo, dp_o, rho_o, ci.eta_pump)
            Pp_f = pump_power(mf, dp_f, rho_f, ci.eta_pump)
            mgg_new = (Pp_o + Pp_f) / w_t
            if abs(mgg_new - mgg) < 1e-9 * (1 + mgg):
                break
            mgg = mgg_new
        res.pump_power_ox, res.pump_power_fuel = Pp_o, Pp_f
        res.p_pump_ox, res.p_pump_fuel = dp_o + ci.tank_p, dp_f + ci.tank_p
        res.turbine_pr = {"gg": pr_t}; res.turbine_T = {"gg": T}; res.turbine_mdot = {"gg": mgg}
        res.mdot_dump = mgg
        res.isp_dump = _dump_isp(cp, g, T, pr_t, ci.eta_turb, p_t_out)
        res.power_mass = 2 * turbopump_mass(res.shaft_power / 2)
        frac = mgg / (ci.mdot_ox + ci.mdot_fuel + mgg)
        res.notes.append(f"GG O/F {of_gg:.3f}, {100*frac:.2f}% of flow to turbine")
        return res

    if cycle == "expander":
        fl = fluid(f.coolant) if f.coolant else None
        if fl is None:
            return CycleResult(cycle, False, notes=["fuel cannot act as expander working fluid"])
        cp = fl.cp(ci.coolant_T_out, pc * 1.5)
        cp = min(cp, 2.5 * fl.cp0(ci.coolant_T_out) / fl.M)
        R = R_UNIV / fl.M
        g = min(cp / max(cp - R, 1e-3), 1.67)
        T_in = ci.coolant_T_out
        p_t_out = p_inj + lines

        def balance(pr_t):
            dp_f = p_t_out * pr_t + ci.dp_cool - ci.tank_p
            P_req = (pump_power(ci.mdot_fuel, dp_f, rho_f, ci.eta_pump)
                     + pump_power(ci.mdot_ox, p_inj + lines - ci.tank_p, rho_o, ci.eta_pump))
            return ci.mdot_fuel * turbine_specific_work(cp, g, T_in, pr_t, ci.eta_turb) - P_req

        prs = np.linspace(1.05, 6.0, 60)
        vals = [balance(p) for p in prs]
        ok = [p for p, v in zip(prs, vals) if v >= 0]
        if not ok:
            res.feasible = False
            res.notes.append(f"expander power deficit: turbine inlet {T_in:.0f} K too cold for Pc={pc/1e5:.0f} bar")
            pr_t = prs[int(np.argmax(vals))]
        else:
            i = prs.tolist().index(ok[0])
            pr_t = brentq(balance, prs[max(i - 1, 0)], ok[0]) if i > 0 else ok[0]
        res.turbine_pr = {"fuel": pr_t}; res.turbine_T = {"fuel": T_in}; res.turbine_mdot = {"fuel": ci.mdot_fuel}
        res.p_pump_fuel = p_t_out * pr_t + ci.dp_cool
        res.p_pump_ox = p_inj + lines
        res.pump_power_fuel = pump_power(ci.mdot_fuel, res.p_pump_fuel - ci.tank_p, rho_f, ci.eta_pump)
        res.pump_power_ox = pump_power(ci.mdot_ox, res.p_pump_ox - ci.tank_p, rho_o, ci.eta_pump)
        res.power_mass = 2 * turbopump_mass(res.shaft_power / 2)
        return res

    # ---------------------------------------------------------- staged combustion
    def staged_branch(rich, T_lim, drive_pumps):
        """Solve PR for a preburner branch; returns (feasible, pr, of_pb, mdot_turb, details)."""
        of_pb, cp, g, T, _ = preburner_gas(ci.ox, ci.fuel, T_lim, pc * 1.5, rich)
        if rich == "fuel":
            m_main = ci.mdot_fuel
            m_turb = m_main * (1 + of_pb)
            m_other = m_main * of_pb
        else:
            m_main = ci.mdot_ox
            m_turb = m_main * (1 + 1 / of_pb)
            m_other = m_main / of_pb
        p_t_out = pc * (1 + ci.gas_inj_dp_frac) + lines  # turbine exhaust feeds main injector

        def pressures(pr_t):
            p_pb = p_t_out * pr_t
            p_disch = p_pb * (1 + ci.pb_inj_dp_frac) + lines
            return p_pb, p_disch

        def deficit(pr_t):
            p_pb, p_d = pressures(pr_t)
            P_req = drive_pumps(p_d, m_other)
            return m_turb * turbine_specific_work(cp, g, T, pr_t, ci.eta_turb) - P_req

        prs = np.exp(np.linspace(np.log(1.05), np.log(8.0), 70))
        vals = np.array([deficit(p) for p in prs])
        if not (vals > 0).any():
            return False, prs[int(np.argmax(vals))], of_pb, m_turb, T, pressures
        i = int(np.argmax(vals > 0))
        pr_t = brentq(deficit, prs[i - 1], prs[i]) if i > 0 else prs[0]
        return True, pr_t, of_pb, m_turb, T, pressures

    dp_o_main = p_inj + lines - ci.tank_p
    dp_f_main = p_inj + lines + ci.dp_cool - ci.tank_p

    if cycle == "fr_staged":
        def drive(p_d, m_ox_pb):
            Pf = pump_power(ci.mdot_fuel, p_d + ci.dp_cool - ci.tank_p, rho_f, ci.eta_pump)
            Po = pump_power(ci.mdot_ox, dp_o_main, rho_o, ci.eta_pump) + pump_power(
                m_ox_pb, p_d - p_inj, rho_o, ci.eta_pump)  # boost stage for preburner ox
            return Pf + Po
        ok, pr_t, of_pb, mt, T, pres = staged_branch("fuel", ci.T_turb_fr, drive)
        p_pb, p_d = pres(pr_t)
        res.p_pump_fuel = p_d + ci.dp_cool
        res.p_pump_ox = p_inj + lines
        res.pump_power_fuel = pump_power(ci.mdot_fuel, res.p_pump_fuel - ci.tank_p, rho_f, ci.eta_pump)
        res.pump_power_ox = drive(p_d, ci.mdot_fuel * of_pb) - res.pump_power_fuel
        res.turbine_pr = {"fr": pr_t}; res.turbine_T = {"fr": T}; res.turbine_mdot = {"fr": mt}
    elif cycle == "or_staged":
        def drive(p_d, m_f_pb):
            Po = pump_power(ci.mdot_ox, p_d - ci.tank_p, rho_o, ci.eta_pump)
            Pf = pump_power(ci.mdot_fuel, dp_f_main, rho_f, ci.eta_pump) + pump_power(
                m_f_pb, p_d - p_inj, rho_f, ci.eta_pump)
            return Po + Pf
        ok, pr_t, of_pb, mt, T, pres = staged_branch("ox", ci.T_turb_or, drive)
        p_pb, p_d = pres(pr_t)
        res.p_pump_ox = p_d
        res.p_pump_fuel = p_inj + lines + ci.dp_cool
        res.pump_power_ox = pump_power(ci.mdot_ox, p_d - ci.tank_p, rho_o, ci.eta_pump)
        res.pump_power_fuel = drive(p_d, ci.mdot_ox / of_pb) - res.pump_power_ox
        res.turbine_pr = {"or": pr_t}; res.turbine_T = {"or": T}; res.turbine_mdot = {"or": mt}
    elif cycle == "ffsc":
        # Split: each preburner drives its own pump; fuel preburner receives a little ox and vice-versa.
        of_fr = preburner_gas(ci.ox, ci.fuel, ci.T_turb_fr, pc * 1.5, "fuel")[0]
        of_or = preburner_gas(ci.ox, ci.fuel, ci.T_turb_or, pc * 1.5, "ox")[0]
        # ox going to fuel-rich PB and fuel going to ox-rich PB must be consistent with totals
        # m_f = m_f_FR + m_f_OR ; m_o = m_o_FR + m_o_OR ; m_o_FR = of_fr m_f_FR ; m_o_OR = of_or m_f_OR
        A = np.array([[1.0, 1.0], [of_fr, of_or]])
        mf_fr, mf_or = np.linalg.solve(A, [ci.mdot_fuel, ci.mdot_ox])
        if mf_fr <= 0 or mf_or <= 0:
            return CycleResult(cycle, False, notes=["FFSC preburner split infeasible at this O/F"])
        _, cpf, gf, Tf, _ = preburner_gas(ci.ox, ci.fuel, ci.T_turb_fr, pc * 1.5, "fuel")
        _, cpo, go, To, _ = preburner_gas(ci.ox, ci.fuel, ci.T_turb_or, pc * 1.5, "ox")
        mt_f, mt_o = mf_fr * (1 + of_fr), mf_or * (1 + of_or)
        p_t_out = pc * (1 + ci.gas_inj_dp_frac) + lines

        def solve_side(m_pump, rho, dp_extra, m_t, cp, g, T):
            def deficit(pr_t):
                p_d = p_t_out * pr_t * (1 + ci.pb_inj_dp_frac) + lines
                return m_t * turbine_specific_work(cp, g, T, pr_t, ci.eta_turb) - pump_power(
                    m_pump, p_d + dp_extra - ci.tank_p, rho, ci.eta_pump)
            prs = np.exp(np.linspace(np.log(1.05), np.log(8.0), 80))
            v = np.array([deficit(p) for p in prs])
            if not (v > 0).any():
                return False, 8.0
            i = int(np.argmax(v > 0))
            return True, (brentq(deficit, prs[i - 1], prs[i]) if i > 0 else prs[0])

        okf, prf = solve_side(ci.mdot_fuel, rho_f, ci.dp_cool, mt_f, cpf, gf, Tf)
        oko, pro = solve_side(ci.mdot_ox, rho_o, 0.0, mt_o, cpo, go, To)
        ok = okf and oko
        pdf = p_t_out * prf * (1 + ci.pb_inj_dp_frac) + lines
        pdo = p_t_out * pro * (1 + ci.pb_inj_dp_frac) + lines
        res.p_pump_fuel, res.p_pump_ox = pdf + ci.dp_cool, pdo
        res.pump_power_fuel = pump_power(ci.mdot_fuel, res.p_pump_fuel - ci.tank_p, rho_f, ci.eta_pump)
        res.pump_power_ox = pump_power(ci.mdot_ox, res.p_pump_ox - ci.tank_p, rho_o, ci.eta_pump)
        res.turbine_pr = {"fr": prf, "or": pro}
        res.turbine_T = {"fr": Tf, "or": To}
        res.turbine_mdot = {"fr": mt_f, "or": mt_o}
    else:
        raise ValueError(f"unknown cycle {cycle!r}; choose from {CYCLES}")

    res.feasible = ok
    if not ok:
        res.notes.append(f"turbine power deficit at Pc={pc/1e5:.0f} bar - reduce Pc or raise turbine inlet temperature")
    res.power_mass = 2 * turbopump_mass(res.shaft_power / 2) * 1.15  # preburner(s) + hot-gas manifold
    return res

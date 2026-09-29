"""Integrated liquid rocket engine model.

EngineDesign (inputs)  ->  evaluate()  ->  EngineResult (performance, geometry,
thermal, cycle, mass, constraint violations).

Couplings resolved here:
  thermochemistry (perfmap) -> losses -> mass flow -> throat size -> contour
  -> regenerative cooling (needs coolant inlet pressure from the cycle)
  -> cycle power balance (needs jacket pressure drop / outlet temperature)
  -> mass model -> thrust/weight.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace

import numpy as np
from scipy.optimize import brentq

from . import propellants as pr
from .cooling import CoolingResult, analyze_cooling, auto_channels
from .cycles import CycleInputs, CycleResult, analyze_cycle
from .detonation import equivalent_pressure
from .mass import MassBreakdown, extension_mass, injector_mass, local_gas_pressure, misc_mass, shell_mass
from .nozzle import (aerospike_contour, bell_divergence_efficiency, cone_divergence_efficiency, rao_angles,
                     thrust_chamber_contour)
from .perfmap import EPS_GRID, PC_GRID, get_map
from .performance import G0, mach_from_area

PA_SL = 101325.0
SEPARATION_KNOCKDOWN = 0.7
_GAS_EQUIV = {"LOX": "GOX", "LH2": "GH2", "LCH4": "GCH4", "GOX": "GOX", "GH2": "GH2", "GCH4": "GCH4"}
_LSTAR = {"LH2": 0.80, "LCH4": 1.0, "RP-1": 1.1, "GH2": 0.6, "GCH4": 0.8}


@dataclass
class EngineDesign:
    name: str = "Engine"
    ox: str = "LOX"
    fuel: str = "LCH4"
    cycle: str = "ffsc"
    combustor: str = "conventional"      # 'conventional' | 'rde' (rotating detonation)
    thrust: float = 2.2e6                # N
    thrust_ref: str = "sl"               # 'sl' | 'vac'
    pc: float = 250e5                    # chamber pressure (RDE: annulus fill pressure) [Pa]
    of: float = 3.6
    eps: float = 35.0
    nozzle: str = "bell"                 # 'bell' | 'cone' | 'aerospike'
    lf: float = 0.8                      # bell length fraction
    cone_angle: float = 15.0
    aerospike_truncation: float = 0.7    # fraction of the ideal plug length removed (XRS-2200-like)
    lstar: float | None = None
    contraction: float | None = None
    eps_regen: float | None = None       # regen cooled to this area ratio; beyond -> radiative extension
    liner: str = "GRCop-42"
    extension: str = "C103"
    film_fraction: float = 0.0
    coolant_velocity: float | None = None
    channel_width: float = 1.2e-3
    wall: float = 0.8e-3
    eta_cstar: float | None = None
    eta_pump: float = 0.78
    eta_turb: float = 0.78
    T_turb_fr: float = 1000.0
    T_turb_or: float = 800.0
    eta_pg: float = 0.35                 # RDE pressure-gain realisation (0..1)
    burn_time: float = 180.0
    integration: float = 0.45            # plumbing/controls mass factor: 1.0 legacy, 0.4 Raptor-2, 0.2 Merlin
    n_chambers: int = 1                  # thrust chambers sharing one turbopump set (RD-170/180 style)
    max_exit_diameter: float | None = None

    def with_(self, **kw):
        return replace(self, **kw)


@dataclass
class EngineResult:
    design: EngineDesign
    isp_vac: float
    isp_sl: float
    isp_vac_ideal: float
    cstar: float
    cf_vac: float
    thrust_vac: float
    thrust_sl: float
    mdot: float
    mdot_ox: float
    mdot_fuel: float
    mdot_dump: float
    pc_effective: float
    Tc: float
    rt: float
    re: float
    length: float
    mass: MassBreakdown
    cooling: CoolingResult | None
    cycle: CycleResult
    contour: object
    efficiencies: dict
    violations: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)
    plug: tuple | None = None
    pe: float = 0.0          # nozzle exit pressure [Pa]
    p_sep_sl: float = 0.0    # Schmucker separation pressure at sea level [Pa] (0 = no risk)
    _isp_fn: object = None

    @property
    def feasible(self):
        return not self.violations

    @property
    def twr_sl(self):
        return self.thrust_sl / (self.mass.total * G0)

    @property
    def twr_vac(self):
        return self.thrust_vac / (self.mass.total * G0)

    def isp_at(self, pa):
        return self._isp_fn(pa)

    def summary(self):
        d = self.design
        s = {
            "name": d.name, "propellants": f"{d.ox}/{d.fuel}", "cycle": d.cycle, "combustor": d.combustor,
            "nozzle": d.nozzle, "pc_bar": d.pc / 1e5, "pc_eff_bar": self.pc_effective / 1e5, "of": d.of,
            "eps": d.eps, "isp_vac_s": self.isp_vac, "isp_sl_s": self.isp_sl, "isp_vac_ideal_s": self.isp_vac_ideal,
            "cstar_ms": self.cstar, "cf_vac": self.cf_vac, "thrust_vac_kN": self.thrust_vac / 1e3,
            "thrust_sl_kN": self.thrust_sl / 1e3, "mdot_kgs": self.mdot, "Tc_K": self.Tc,
            "throat_diam_m": 2 * self.rt, "exit_diam_m": 2 * self.re, "length_m": self.length,
            "mass_kg": self.mass.total, "twr_sl": self.twr_sl, "twr_vac": self.twr_vac,
            "shaft_power_MW": self.cycle.shaft_power / 1e6,
            "pump_p_ox_bar": self.cycle.p_pump_ox / 1e5, "pump_p_fuel_bar": self.cycle.p_pump_fuel / 1e5,
            "pe_bar": self.pe / 1e5, "sl_separation_margin": (self.pe / self.p_sep_sl) if self.p_sep_sl else None,
            "feasible": self.feasible, "violations": self.violations,
        }
        if self.cooling is not None:
            s.update(max_wall_T_K=self.cooling.max_Twg, wall_T_limit_K=self.cooling.T_limit,
                     max_heat_flux_MWm2=self.cooling.max_q / 1e6, coolant_dT_K=self.cooling.dT_coolant,
                     coolant_dp_bar=self.cooling.dP_coolant / 1e5, heat_load_MW=self.cooling.Q_total / 1e6)
        return s


def default_contraction(dt):
    return float(np.clip(8.0 * (dt * 100) ** -0.6 + 1.25, 1.6, 6.0))


def default_eta_cstar(d: EngineDesign):
    if d.combustor == "rde":
        return 0.955
    if d.cycle in ("ffsc",):
        return 0.993     # gas-gas injection
    if d.cycle in ("fr_staged", "or_staged", "expander"):
        return 0.99      # gas-liquid
    return 0.978         # liquid-liquid


def kinetic_fraction(pc, rt):
    """Fraction of the (shifting - frozen) Isp gap lost to finite-rate recombination."""
    # Calibrated so H2/O2 kinetic losses are ~0.5-1% (TDK results for RS-25 / RL10) and grow for small, low-Pc thrusters
    return 1.0 / (1.0 + ((pc / 1e5) * (rt * 100) / 15.0) ** 0.7)


def boundary_layer_eff(pc, rt, eps):
    return 1.0 - 0.0045 * (max(eps, 2) / 50.0) ** 0.1 * (3000.0 / max((pc / 1e5) * (rt * 100), 1.0)) ** 0.2


def _clip_map(of, pc, eps, pmap):
    lo, hi = pmap.of_range
    return (float(np.clip(of, lo, hi)), float(np.clip(pc, PC_GRID[0], PC_GRID[-1])),
            float(np.clip(eps, EPS_GRID[0], EPS_GRID[-1])))


def evaluate(d: EngineDesign) -> EngineResult:
    """Evaluate a design; iterates main-chamber sizing so total thrust (incl. open-cycle dump) meets spec."""
    res = _evaluate(d)
    for _ in range(4):
        F = res.thrust_sl if d.thrust_ref == "sl" else res.thrust_vac
        if abs(F / d.thrust - 1) < 2e-4 or res.mdot_dump == 0:
            break
        sized = res.design.thrust * d.thrust / F
        res = _evaluate(replace(d, thrust=sized))
    res.design = d
    return res


def _evaluate(d: EngineDesign) -> EngineResult:
    viol, notes = {}, []
    pmap = get_map(d.ox, d.fuel, verbose=False)
    of_lo, of_hi = pmap.of_range
    if not (of_lo <= d.of <= of_hi):
        viol["of_range"] = abs(d.of - np.clip(d.of, of_lo, of_hi)) / d.of

    # ------------------------------------------------ combustor & thermochemistry
    pc_eff = d.pc
    cj = None
    if d.combustor == "rde":
        gox, gfu = _GAS_EQUIV.get(d.ox), _GAS_EQUIV.get(d.fuel)
        if gox is None or gfu is None:
            raise ValueError("RDE combustor supported for O2 with H2/CH4")
        pc_eff, cj = equivalent_pressure(gox, gfu, d.of, min(d.pc, 60e5), d.eta_pg)
        pc_eff = d.pc * pc_eff / min(d.pc, 60e5)
        notes.append(f"RDE: CJ D={cj.D:.0f} m/s, P_CJ/p1={cj.p_ratio:.1f}, ideal gain {cj.pgr_ideal:.2f}, "
                     f"realised Pc_eq={pc_eff/1e5:.0f} bar")
    of, pcq, eps = _clip_map(d.of, pc_eff, d.eps, pmap)
    pt = pmap(of, pcq, eps)

    eta_c = d.eta_cstar or default_eta_cstar(d)
    if d.nozzle == "cone":
        lam = cone_divergence_efficiency(d.cone_angle)
    elif d.nozzle == "aerospike":
        lam = 0.99 - 0.02 * d.aerospike_truncation    # truncated-plug base / expansion losses (0.976 at 70%)
    else:
        lam = bell_divergence_efficiency(d.lf)
    cstar = eta_c * pt.cstar

    # losses depend on throat size -> iterate
    rt = 0.1
    film_loss = 1.0 - 0.45 * d.film_fraction      # film coolant expands at low temperature
    for _ in range(4):
        fk = kinetic_fraction(pc_eff, rt)
        ebl = boundary_layer_eff(pc_eff, rt, eps)
        isp_kin = pt.isp_vac - fk * (pt.isp_vac - pt.isp_vac_frozen)
        isp_vac = eta_c * lam * ebl * film_loss * isp_kin
        cf_vac = isp_vac * G0 / cstar

        def isp_fixed(pa, isp_vac=isp_vac):
            return isp_vac - pa * eps * cstar / (pc_eff * G0)

        if d.nozzle == "aerospike":
            pe_design = pt.pe
            scale = isp_vac / pt.isp_vac

            def isp_fn(pa, isp_fixed=isp_fixed, scale=scale, pe_design=pe_design):
                if pa <= pe_design:
                    return isp_fixed(pa)
                # altitude compensation: expansion adapts to ambient (ideal eps_pa from perf map)
                f = lambda le: np.log(pmap(of, pcq, np.exp(le)).pe) - np.log(pa)
                try:
                    le = brentq(f, np.log(1.5), np.log(eps))
                    e_pa = np.exp(le)
                    p2 = pmap(of, pcq, e_pa)
                    return 0.985 * scale * p2.isp_vac - pa * e_pa * cstar / (pc_eff * G0)
                except ValueError:
                    return isp_fixed(pa)
        else:
            isp_fn = isp_fixed
        isp_sl = isp_fn(PA_SL)
        isp_ref = isp_sl if d.thrust_ref == "sl" else isp_vac
        if isp_ref <= 0:
            viol["negative_sl_thrust"] = 1.0
            isp_ref = max(isp_vac * 0.3, 1.0)
        mdot = d.thrust / (isp_ref * G0)
        At = cstar * (mdot / d.n_chambers) / pc_eff
        rt = float(np.sqrt(At / np.pi))
    mdot_ox, mdot_f = mdot * of / (1 + of), mdot / (1 + of)
    re = rt * np.sqrt(eps)

    # ------------------------------------------------------------ geometry
    lstar = d.lstar or (_LSTAR.get(d.fuel, 1.0) * (0.8 if d.cycle in ("ffsc", "fr_staged", "or_staged") else 1.0))
    if d.combustor == "rde":
        lstar = 0.35
    cr = d.contraction or default_contraction(2 * rt)
    kind = "cone" if d.nozzle == "cone" else "bell"
    eps_nozzle = eps if d.nozzle != "aerospike" else min(eps, 4.0)   # aerospike: short internal shroud
    contour = thrust_chamber_contour(rt, eps_nozzle, lstar, cr, kind, d.lf, d.cone_angle)
    plug = None
    if d.nozzle == "aerospike":
        g = pt.gamma_t
        px, pr_, Lfull = aerospike_contour(re, eps, g, d.aerospike_truncation)
        plug = (px, pr_)
        length = contour.x[contour.i_throat] - contour.x[0] + px[-1]
    else:
        length = contour.length
    if d.max_exit_diameter and 2 * re > d.max_exit_diameter:
        viol["exit_diameter"] = (2 * re - d.max_exit_diameter) / d.max_exit_diameter

    # ------------------------------------------------ cooling <-> cycle iteration
    fuel = pr.get(d.fuel)
    coolant = fuel.coolant
    eps_regen = d.eps_regen if d.eps_regen is not None else min(eps_nozzle, 30.0)
    cooling = None
    p_cool_in = d.pc * 1.6
    cyc = None
    for _pass in range(2):
        if coolant:
            v_cool = d.coolant_velocity
            if v_cool is None and d.cycle == "expander":
                v_cool = {"H2": 110.0, "CH4": 55.0, "RP1": 20.0}[coolant]   # expanders trade h_c for low jacket dp
            ch = auto_channels(rt, mdot_f / d.n_chambers, coolant, p_cool_in, fuel.T_storage + 5.0, w_throat=d.channel_width,
                               wall=d.wall, v_target=v_cool, material=d.liner, eps_regen=eps_regen,
                               film_fraction=d.film_fraction)
            hg_factor = 0.65 if d.fuel == "RP-1" else 1.0         # carbon deposit layer
            cooling = analyze_cooling(contour, pc_eff, cstar, pt.Tc * eta_c**2, pt.gamma_t, pt.Mt,
                                      mdot_f / d.n_chambers, coolant,
                                      fuel.T_storage + 5.0, p_cool_in, ch, hg_factor=hg_factor,
                                      chamber_hg_factor=2.2 if d.combustor == "rde" else 1.0)
        ci = CycleInputs(d.ox, d.fuel, d.pc, mdot_ox, mdot_f,
                         dp_cool=cooling.dP_coolant if cooling else 0.0,
                         coolant_T_out=cooling.T_out if cooling else 300.0,
                         coolant_h_gain=(cooling.h_out - cooling.h_in) if cooling else 0.0,
                         inj_dp_frac=0.30 if d.combustor == "rde" else 0.15,
                         eta_pump=d.eta_pump, eta_turb=d.eta_turb, T_turb_fr=d.T_turb_fr, T_turb_or=d.T_turb_or,
                         burn_time=d.burn_time)
        cyc = analyze_cycle(d.cycle, ci)
        p_new = max(cyc.p_pump_fuel, d.pc * 1.2)
        if abs(p_new - p_cool_in) < 0.02 * p_cool_in:
            break
        p_cool_in = p_new

    if not cyc.feasible:
        viol["cycle_power"] = 1.0
        notes += cyc.notes
    if cooling is not None:
        if cooling.max_Twg > cooling.T_limit:
            viol["wall_temperature"] = (cooling.max_Twg - cooling.T_limit) / cooling.T_limit
        if cooling.dP_coolant > 0.45 * p_cool_in:
            viol["coolant_dp"] = (cooling.dP_coolant - 0.45 * p_cool_in) / p_cool_in
        if cooling.min_channel_width < 0.5e-3:
            viol["channel_width"] = (0.5e-3 - cooling.min_channel_width) / 0.5e-3
        if cooling.decomposition_margin < 0:
            viol["coolant_decomposition"] = -cooling.decomposition_margin / 1000.0
        notes += cooling.notes
    else:
        notes.append(f"{d.fuel} not modelled as regenerative coolant: ablative/film-cooled chamber assumed")
    if d.cycle == "pressure_fed" and d.pc > 40e5:
        viol["pressure_fed_pc"] = (d.pc - 40e5) / 40e5

    # GG / open-cycle dump flow adds (low-Isp) thrust and propellant consumption
    mdot_dump = cyc.mdot_dump
    thrust_vac = mdot * isp_vac * G0 + mdot_dump * cyc.isp_dump * G0
    thrust_sl = mdot * isp_sl * G0 + mdot_dump * max(cyc.isp_dump * 0.8, 0) * G0
    mtot = mdot + mdot_dump
    isp_vac_eng = thrust_vac / (mtot * G0)
    isp_sl_eng = thrust_sl / (mtot * G0)
    main_isp_fn = isp_fn

    def engine_isp(pa):
        return (mdot * main_isp_fn(pa) + mdot_dump * cyc.isp_dump * (1 - 0.2 * pa / PA_SL)) / mtot

    # ---------------------------------------------------------------- mass
    m = MassBreakdown()
    it, ic = contour.i_throat, contour.i_exit_chamber
    x, r = contour.x, contour.r
    ar = contour.area_ratio
    pg = local_gas_pressure(ar, it, pc_eff, pt.gamma_t)
    reg_end = len(x) if eps_nozzle <= eps_regen else int(np.argmax((np.arange(len(x)) > it) & (ar > eps_regen))) + 1
    m.chamber = shell_mass(x[:it + 1], r[:it + 1], pg[:it + 1], p_cool_in, d.liner, d.wall, 0.45, 3e-3)
    m.nozzle_regen = shell_mass(x[it:reg_end], r[it:reg_end], pg[it:reg_end], p_cool_in, d.liner, d.wall, 0.45,
                                3e-3)
    if reg_end < len(x):
        m.nozzle_extension = extension_mass(x[reg_end - 1:], r[reg_end - 1:], d.extension)
    m.injector = injector_mass(r[0], d.pc)
    if d.n_chambers > 1:
        m.chamber *= d.n_chambers
        m.nozzle_regen *= d.n_chambers
        m.nozzle_extension *= d.n_chambers
        m.injector *= d.n_chambers
    tp_frac = 0.87 if d.cycle in ("fr_staged", "or_staged", "ffsc") else 1.0
    m.turbomachinery = cyc.power_mass * tp_frac
    m.preburners_gg = cyc.power_mass * (1 - tp_frac)
    m.valves_lines, m.controls_gimbal = misc_mass(thrust_vac, d.pc, d.integration)
    if d.cycle == "gas_generator":
        m.preburners_gg = 0.05 * m.turbomachinery + 5.0
    if plug is not None:
        px, prr = plug
        m.plug = shell_mass(px, prr, np.full(len(px), 0.3 * pc_eff), p_cool_in, d.liner, d.wall, 0.45,
                            3e-3) * 1.3 + 0.1 * m.chamber
    if d.combustor == "rde":
        m.injector *= 1.25   # annular injector with high-stiffness elements

    pe = pt.pe * pc_eff / pcq
    if d.nozzle == "aerospike":
        p_sep = 0.0
    else:
        Me = mach_from_area(eps, pt.gamma_t)
        # Schmucker with knock-down for TOP bells (restricted-shock separation; RS-25/Vulcain 2 run at SL)
        p_sep = SEPARATION_KNOCKDOWN * PA_SL * (1.88 * Me - 1) ** -0.64

    effs = {"eta_cstar": eta_c, "divergence": lam, "boundary_layer": ebl, "kinetic_fraction_lost": fk,
            "film": film_loss, "overall_vac": isp_vac_eng / pt.isp_vac}
    return EngineResult(design=d, isp_vac=isp_vac_eng, isp_sl=isp_sl_eng, isp_vac_ideal=pt.isp_vac, cstar=cstar,
                        cf_vac=cf_vac, thrust_vac=thrust_vac, thrust_sl=thrust_sl, mdot=mtot, mdot_ox=mdot_ox,
                        mdot_fuel=mdot_f, mdot_dump=mdot_dump, pc_effective=pc_eff, Tc=pt.Tc, rt=rt, re=re,
                        length=float(length), mass=m, cooling=cooling, cycle=cyc, contour=contour,
                        efficiencies=effs, violations=viol, notes=notes, plug=plug, pe=pe, p_sep_sl=p_sep,
                        _isp_fn=engine_isp)

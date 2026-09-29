"""JSON-friendly facade used by the CLI and the web server."""
from __future__ import annotations

import math
import warnings
from dataclasses import asdict, fields

import numpy as np

from . import propellants as pr
from .cycles import CYCLE_INFO, CYCLES
from .engine import PA_SL, EngineDesign, evaluate
from .materials import MATERIALS
from .mission import StageSpec, stage_performance


def clean(o):
    """Recursively convert numpy / non-finite values into JSON-safe python objects."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return f if math.isfinite(f) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def design_from(d: dict) -> EngineDesign:
    names = {f.name for f in fields(EngineDesign)}
    kw = {k: v for k, v in d.items() if k in names and v is not None and v != ""}
    for k in ("pc",):
        if k in kw and kw[k] < 5000:   # given in bar
            kw[k] = kw[k] * 1e5
    return EngineDesign(**kw)


def stage_from(d: dict | None) -> StageSpec | None:
    if not d:
        return None
    names = {f.name for f in fields(StageSpec)}
    return StageSpec(**{k: v for k, v in d.items() if k in names and v is not None})


def altitude_curve(res, n=40):
    alts = np.linspace(0, 60e3, n)
    pa = PA_SL * np.exp(-alts / 7200.0)
    pa[-1] = 0.0
    return {"alt_km": (alts / 1e3).tolist(), "isp": [float(res.isp_at(p)) for p in pa],
            "pa_bar": (pa / 1e5).tolist()}


def evaluate_json(design: dict, stage: dict | None = None) -> dict:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d = design_from(design)
        res = evaluate(d)
    out = {"design": asdict(d), "summary": res.summary(), "efficiencies": res.efficiencies,
           "mass": res.mass.as_dict(), "notes": res.notes,
           "contour": {"x": res.contour.x, "r": res.contour.r, "i_throat": res.contour.i_throat},
           "altitude": altitude_curve(res),
           "cycle": {"name": res.cycle.cycle, "feasible": res.cycle.feasible,
                     "pump_power_ox_MW": res.cycle.pump_power_ox / 1e6,
                     "pump_power_fuel_MW": res.cycle.pump_power_fuel / 1e6,
                     "p_pump_ox_bar": res.cycle.p_pump_ox / 1e5, "p_pump_fuel_bar": res.cycle.p_pump_fuel / 1e5,
                     "turbine_pr": res.cycle.turbine_pr, "turbine_T": res.cycle.turbine_T,
                     "turbine_mdot": res.cycle.turbine_mdot, "mdot_dump": res.cycle.mdot_dump,
                     "tank_p_bar": res.cycle.tank_p / 1e5, "notes": res.cycle.notes}}
    if res.plug is not None:
        out["plug"] = {"x": res.plug[0], "r": res.plug[1]}
    c = res.cooling
    if c is not None:
        out["cooling"] = {"x": c.x, "r": c.r, "q_MW": c.q / 1e6, "Twg": c.Twg, "Twc": c.Twc, "Tb": c.Tb,
                          "p_bar": c.Pc / 1e5, "v": c.velocity, "T_limit": c.T_limit}
    sp = stage_from(stage)
    if sp is not None:
        st = stage_performance(res, sp)
        out["stage"] = asdict(st)
    return clean(out)


def sweep_json(design: dict, var: str, values, stage=None) -> dict:
    rows = []
    for v in values:
        dd = dict(design)
        dd[var] = v
        try:
            r = evaluate_json(dd, stage)
            s = r["summary"]
            row = {var: v, "isp_vac": s["isp_vac_s"], "isp_sl": s["isp_sl_s"], "twr": s["twr_vac"],
                   "wall_T": s.get("max_wall_T_K"), "mass": s["mass_kg"], "feasible": s["feasible"],
                   "power": s["shaft_power_MW"]}
            if "stage" in r:
                row["dv"] = r["stage"]["dv"]
                row["payload"] = r["stage"]["payload_for_dv"]
            rows.append(row)
        except Exception as e:  # noqa: BLE001
            rows.append({var: v, "error": repr(e)})
    return clean({"var": var, "rows": rows})


def meta_json() -> dict:
    from .reference import REFERENCE_ENGINES
    return clean({
        "propellants": {k: {"role": p.role, "T": p.T_storage, "density": p.density, "coolant": p.coolant,
                            "gaseous": p.gaseous} for k, p in pr.PROPELLANTS.items()},
        "cycles": {c: CYCLE_INFO[c] for c in CYCLES},
        "materials": {k: {"name": m.name, "T_max": m.T_max, "k": m.k, "notes": m.notes} for k, m in MATERIALS.items()},
        "references": {k: {"design": asdict(d), "data": ref} for k, (d, ref) in REFERENCE_ENGINES.items()},
        "default_design": asdict(EngineDesign()),
        "default_stage": asdict(StageSpec(dv_required=3000.0)),
    })


def validate_json() -> list:
    from .reference import REFERENCE_ENGINES
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for k, (d, ref) in REFERENCE_ENGINES.items():
            r = evaluate(d)
            rows.append({"engine": k, "isp_vac": r.isp_vac, "isp_vac_ref": ref.get("isp_vac"),
                         "isp_sl": r.isp_sl if d.eps < 100 else None, "isp_sl_ref": ref.get("isp_sl"),
                         "mass": r.mass.total, "mass_ref": ref.get("mass"), "twr": r.twr_vac,
                         "wall_T": r.cooling.max_Twg if r.cooling else None})
    return clean(rows)


WEB_PAIRS = (("LOX", "LCH4"), ("LOX", "RP-1"), ("LOX", "LH2"))


def meta_web_json() -> dict:
    """meta_json restricted to the propellants with shipped performance maps (static/browser build)."""
    m = meta_json()
    allowed = {p for pair in WEB_PAIRS for p in pair}
    m["propellants"] = {k: v for k, v in m["propellants"].items() if k in allowed}
    m["cycles"] = {k: v for k, v in m["cycles"].items()}
    return m


def optimize_json(design: dict, stage: dict | None = None, objective: str | None = None, bounds: dict | None = None,
                  maxiter: int = 10, n_explore: int = 48, popsize: int = 8, polish: bool = False, workers=None) -> dict:
    from .optimize import Problem, optimize
    d = design_from(design)
    st = stage_from(stage)
    prob = Problem(d, objective=objective or ("payload" if st else "isp_vac"), stage=st,
                   bounds={k: tuple(v) for k, v in (bounds or {}).items()})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = optimize(prob, n_explore=int(n_explore), maxiter=int(maxiter), popsize=int(popsize), polish=polish,
                     workers=workers)
    best = evaluate_json(asdict(r.design), stage)
    return clean({"record": r.record, "best": best, "history": r.history,
                  "samples": [s for s in r.samples if "error" not in s], "evals": r.n_evals, "time": r.wall_time})

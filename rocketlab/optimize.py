"""Design-space exploration and optimisation.

* explore():    Latin-hypercube sampling of the design space (parallel)
* pareto():     non-dominated filtering on any set of objectives
* optimize():   differential evolution (penalty-constrained, parallel), seeded by exploration
* trade_study(): run optimize() over architectures (propellants x cycle x combustor x nozzle)
                 and rank them - the platform's "find the most optimal engine" entry point.
"""
from __future__ import annotations

import math
import multiprocessing as mp
import os
import sys
import time
import warnings
from dataclasses import asdict, dataclass, field

import numpy as np
from scipy.optimize import differential_evolution
from scipy.stats import qmc

from . import propellants as pr
from .engine import EngineDesign, evaluate
from .mission import StageSpec, stage_performance

PC_BOUNDS = {  # bar
    "pressure_fed": (5, 40), "electric": (10, 150), "gas_generator": (30, 200), "expander": (20, 160),
    "fr_staged": (80, 400), "or_staged": (80, 400), "ffsc": (100, 500),
}
OBJECTIVES = ("isp_vac", "isp_sl", "twr", "stage_dv", "payload", "isp_traj")


@dataclass
class Problem:
    base: EngineDesign
    objective: str = "payload"
    stage: StageSpec | None = None
    bounds: dict = field(default_factory=dict)   # name -> (lo, hi); pc in bar, of as fraction of stoichiometric
    min_twr: float | None = None                  # engine T/W (vac) floor
    min_separation_margin: float = 1.0
    scale: float = 1.0                            # objective normalisation (set by optimize)

    def default_bounds(self):
        d = self.base
        b = {"pc": PC_BOUNDS.get(d.cycle, (20, 300)),
             "of": (0.55, 1.0) if d.fuel not in ("LH2", "GH2") else (0.5, 0.95),
             "eps": (6, 90) if (self.stage and self.stage.kind == "booster") else (20, 400)}
        if d.combustor == "rde":
            b["pc"] = (10, min(b["pc"][1], 150))
            b["eta_pg"] = (d.eta_pg, d.eta_pg)
        b.update(self.bounds)
        return {k: v for k, v in b.items() if v[1] > v[0]}

    @property
    def names(self):
        return list(self.default_bounds())


_LOG_VARS = {"pc", "eps", "thrust"}


def _decode(x, problem: Problem) -> EngineDesign:
    bnds = problem.default_bounds()
    kw = {}
    st = pr.stoichiometric_of(pr.get(problem.base.ox), pr.get(problem.base.fuel))
    for xi, (name, (lo, hi)) in zip(x, bnds.items()):
        v = math.exp(math.log(lo) + xi * (math.log(hi) - math.log(lo))) if name in _LOG_VARS else lo + xi * (hi - lo)
        if name == "pc":
            v *= 1e5
        if name == "of":
            v *= st
        kw[name] = float(v)
    return problem.base.with_(**kw)


def _encode(design: EngineDesign, problem: Problem):
    """Inverse of _decode: map a design into this problem's unit hypercube (clipped)."""
    st = pr.stoichiometric_of(pr.get(problem.base.ox), pr.get(problem.base.fuel))
    x = []
    for name, (lo, hi) in problem.default_bounds().items():
        v = getattr(design, name)
        if name == "pc":
            v /= 1e5
        if name == "of":
            v /= st
        u = (math.log(v) - math.log(lo)) / (math.log(hi) - math.log(lo)) if name in _LOG_VARS else (v - lo) / (hi - lo)
        x.append(min(max(u, 0.0), 1.0))
    return np.array(x)


def score(res, problem: Problem):
    """Return (objective value [bigger is better], violation dict)."""
    viol = dict(res.violations)
    obj = problem.objective
    sp = None
    if problem.stage is not None:
        sp = stage_performance(res, problem.stage)
        thr = problem.stage.min_throttle if problem.stage.kind == "booster" else 1.0
        if problem.stage.kind == "booster" and res.pe * thr < problem.min_separation_margin * res.p_sep_sl:
            viol["sl_separation"] = 1 - res.pe * thr / (problem.min_separation_margin * res.p_sep_sl)
        if not np.isfinite(sp.n_engines):
            viol["stage_twr"] = 1.0
    if problem.min_twr and res.twr_vac < problem.min_twr:
        viol["engine_twr"] = (problem.min_twr - res.twr_vac) / problem.min_twr
    if obj == "isp_vac":
        val = res.isp_vac
    elif obj == "isp_sl":
        val = res.isp_sl
    elif obj == "twr":
        val = res.twr_vac
    elif obj == "isp_traj":
        val = sp.isp_eff
    elif obj == "stage_dv":
        val = sp.dv
    elif obj == "payload":
        val = sp.payload_for_dv if sp.payload_for_dv is not None else sp.dv
    else:
        raise ValueError(obj)
    return float(val), viol, sp


def _objective(x, problem: Problem):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = evaluate(_decode(x, problem))
            val, viol, _ = score(res, problem)
    except Exception:
        return 1e6
    pen = sum(min(v, 5.0) for v in viol.values())
    return -val / problem.scale + (10.0 * pen + (1.0 if pen > 0 else 0.0))


def _record(design: EngineDesign, problem: Problem):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = evaluate(design)
            val, viol, sp = score(res, problem)
        rec = res.summary()
        rec["violations"] = viol
        rec["feasible"] = not viol
        rec["objective"] = val
        rec["lf"] = design.lf
        rec["film_fraction"] = design.film_fraction
        if sp is not None:
            rec.update(stage_isp=sp.isp_eff, stage_dv=sp.dv, stage_payload=sp.payload_for_dv,
                       n_engines=sp.n_engines, stage_gross=sp.gross_mass, stage_dry=sp.dry_mass,
                       tank_volume=sp.tank_volume)
        return rec
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e), "feasible": False}


def _eval_point(args):
    x, problem = args
    return _record(_decode(x, problem), problem)


class _SerialPool:
    """Stand-in for multiprocessing.Pool where processes are unavailable (browser / Pyodide) or workers == 1."""

    def map(self, fn, it, chunksize=None):
        return list(map(fn, it))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _pool(workers):
    if workers == 1 or sys.platform == "emscripten":
        return _SerialPool()
    ctx = mp.get_context("fork") if sys.platform.startswith("linux") else mp.get_context()
    return ctx.Pool(workers or max(1, (os.cpu_count() or 2) - 1))


def explore(problem: Problem, n=512, seed=0, workers=None):
    """Latin hypercube sample of the design space. Returns list of result dicts (with 'x')."""
    dim = len(problem.names)
    X = qmc.LatinHypercube(d=dim, seed=seed).random(n)
    with _pool(workers) as pool:
        recs = pool.map(_eval_point, [(x, problem) for x in X], chunksize=4)
    for x, r in zip(X, recs):
        r["x"] = x.tolist()
    return recs


def pareto(records, keys=("isp_vac_s", "twr_vac"), feasible_only=True):
    """Non-dominated subset maximising every key."""
    pts = [r for r in records if "error" not in r and (r.get("feasible") or not feasible_only)]
    P = np.array([[r[k] for k in keys] for r in pts]) if pts else np.zeros((0, len(keys)))
    keep = []
    for i, p in enumerate(P):
        dominated = np.any(np.all(P >= p, axis=1) & np.any(P > p, axis=1))
        if not dominated:
            keep.append(pts[i])
    return sorted(keep, key=lambda r: r[keys[0]])


@dataclass
class OptResult:
    design: EngineDesign
    record: dict
    history: list
    n_evals: int
    wall_time: float
    samples: list


def optimize(problem: Problem, n_explore=256, maxiter=60, popsize=12, seed=1, workers=None, polish=True,
             verbose=False, seeds=()) -> OptResult:
    """seeds: EngineDesigns (e.g. optima of related architectures) injected into the initial population."""
    t0 = time.time()
    names = problem.names
    dim = len(names)
    samples = explore(problem, n_explore, seed=seed, workers=workers) if n_explore else []
    good = [abs(s["objective"]) for s in samples if "error" not in s and s["feasible"]]
    if not good:
        good = [abs(s["objective"]) for s in samples if "error" not in s] or [1.0]
    problem.scale = max(float(np.max(good)), 1e-6)
    # seed DE population with the best feasible explored points (fill rest with LHS)
    npop = popsize * dim
    ranked = sorted([s for s in samples if "error" not in s],
                    key=lambda r: (not r["feasible"], -r["objective"]))
    init = np.array([r["x"] for r in ranked[: npop // 2]]) if ranked else np.zeros((0, dim))
    if seeds:
        sx = np.array([_encode(sd, problem) for sd in seeds])
        init = np.vstack([sx, init]) if len(init) else sx
    rest = qmc.LatinHypercube(d=dim, seed=seed + 7).random(max(npop - len(init), 5))
    init = np.vstack([init, rest]) if len(init) else rest
    history = []

    def cb(xk, convergence=None):
        history.append(float(_objective(xk, problem)))
        if verbose:
            print(f"  gen {len(history):3d}  f={history[-1]:.5f}", flush=True)

    with _pool(workers) as pool:
        res = differential_evolution(_objective, [(0.0, 1.0)] * dim, args=(problem,), init=init, maxiter=maxiter,
                                     tol=1e-6, atol=1e-6, mutation=(0.5, 0.9), recombination=0.8, seed=seed,
                                     polish=False, updating="deferred", workers=pool.map, callback=cb)
    x = res.x
    if polish:
        from scipy.optimize import minimize
        loc = minimize(_objective, x, args=(problem,), method="Nelder-Mead", bounds=[(0.0, 1.0)] * dim,
                       options={"xatol": 1e-4, "fatol": 1e-7, "maxfev": 150})
        if loc.fun < res.fun:
            x = loc.x
    best = _decode(x, problem)
    rec = _record(best, problem)
    rec["x"] = list(map(float, x))
    return OptResult(best, rec, history, int(res.nfev) + n_explore, time.time() - t0, samples)


def architectures(kind="booster", include_frontier=True):
    """Candidate engine architectures for a trade study."""
    arch = []
    for ox, fuel in (("LOX", "LCH4"), ("LOX", "RP-1"), ("LOX", "LH2")):
        for cyc in ("gas_generator", "or_staged", "fr_staged", "ffsc", "expander", "electric"):
            if cyc == "expander" and fuel == "RP-1":
                continue
            if cyc == "fr_staged" and fuel == "RP-1":
                continue   # kerosene fuel-rich preburners soot
            if cyc == "electric" and kind == "booster":
                continue
            if cyc == "expander" and kind == "booster" and fuel != "LH2":
                continue
            arch.append(dict(ox=ox, fuel=fuel, cycle=cyc, combustor="conventional", nozzle="bell"))
    if include_frontier:
        arch.append(dict(ox="LOX", fuel="LCH4", cycle="ffsc", combustor="rde", nozzle="bell"))
        arch.append(dict(ox="LOX", fuel="LH2", cycle="fr_staged", combustor="rde", nozzle="bell"))
        if kind == "booster":
            arch.append(dict(ox="LOX", fuel="LCH4", cycle="ffsc", combustor="conventional", nozzle="aerospike"))
            arch.append(dict(ox="LOX", fuel="RP-1", cycle="or_staged", combustor="conventional", nozzle="aerospike"))
    return arch


def arch_label(a):
    s = f"{a['ox']}/{a['fuel']} {a['cycle']}"
    if a.get("combustor", "conventional") != "conventional":
        s += " +RDE"
    if a.get("nozzle", "bell") != "bell":
        s += f" +{a['nozzle']}"
    return s


def trade_study(base: EngineDesign, stage: StageSpec, archs=None, objective="payload", maxiter=40,
                n_explore=128, workers=None, verbose=True, extra_bounds=None):
    archs = archs or architectures(stage.kind)
    out = []
    found = []   # (arch, optimal design) for cross-seeding related architectures
    for a in archs:
        t = time.time()
        prob = Problem(base.with_(**a, name=arch_label(a)), objective=objective, stage=stage,
                       bounds=dict(extra_bounds or {}))
        try:
            seeds = [prob.base.with_(**{k: getattr(dsn, k) for k in prob.default_bounds()})
                     for aa, dsn in found if aa["ox"] == a["ox"] and aa["fuel"] == a["fuel"]]
            r = optimize(prob, n_explore=n_explore, maxiter=maxiter, workers=workers, seeds=seeds)
            if r.record.get("feasible"):
                found.append((a, r.design))
            rec = r.record
            rec["architecture"] = arch_label(a)
            rec["arch"] = a
            rec["samples"] = [s for s in r.samples if "error" not in s]
            rec["history"] = r.history
            out.append(rec)
            if verbose:
                print(f"{arch_label(a):38s} obj={rec['objective']:10.1f} feasible={rec['feasible']} "
                      f"Pc={rec['pc_bar']:.0f} O/F={rec['of']:.2f} eps={rec['eps']:.1f} "
                      f"Isp={rec['isp_sl_s']:.1f}/{rec['isp_vac_s']:.1f} T/W={rec['twr_vac']:.0f} "
                      f"({time.time()-t:.0f}s)", flush=True)
        except Exception as e:  # noqa: BLE001
            if verbose:
                print(f"{arch_label(a):38s} FAILED: {e!r}")
    out.sort(key=lambda r: (not r["feasible"], -r["objective"]))
    return out

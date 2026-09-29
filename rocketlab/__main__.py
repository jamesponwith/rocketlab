"""Command-line interface:  python -m rocketlab <command> [options]

  analyze   evaluate one engine design           (--ox LOX --fuel LCH4 --cycle ffsc --pc 300 --of 3.6 --eps 34 ...)
  validate  compare model against flight engines
  optimize  optimise one architecture for an objective
  trade     rank architectures (propellant x cycle x frontier tech) for a stage
  serve     start the interactive web dashboard
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings

warnings.filterwarnings("ignore")


def _design_args(p):
    g = p.add_argument_group("engine design")
    g.add_argument("--name", default="Engine")
    g.add_argument("--ox", default="LOX")
    g.add_argument("--fuel", default="LCH4")
    g.add_argument("--cycle", default="ffsc")
    g.add_argument("--combustor", default="conventional", choices=["conventional", "rde"])
    g.add_argument("--nozzle", default="bell", choices=["bell", "cone", "aerospike"])
    g.add_argument("--thrust", type=float, default=2200.0, help="kN")
    g.add_argument("--thrust-ref", default="sl", choices=["sl", "vac"])
    g.add_argument("--pc", type=float, default=250.0, help="bar")
    g.add_argument("--of", type=float, default=3.6)
    g.add_argument("--eps", type=float, default=35.0)
    g.add_argument("--lf", type=float, default=0.8)
    g.add_argument("--liner", default="GRCop-42")
    g.add_argument("--film", type=float, default=0.0)
    g.add_argument("--eta-pg", type=float, default=0.35)
    g.add_argument("--integration", type=float, default=0.45)
    g.add_argument("--eps-regen", type=float, default=None)
    g.add_argument("--max-exit-diameter", type=float, default=None)


def _stage_args(p):
    g = p.add_argument_group("stage (vehicle context)")
    g.add_argument("--stage", default="booster", choices=["booster", "upper", "lander", "none"])
    g.add_argument("--prop-mass", type=float, default=3400.0, help="tonnes of propellant")
    g.add_argument("--payload", type=float, default=1500.0, help="tonnes above this stage")
    g.add_argument("--twr", type=float, default=1.4)
    g.add_argument("--dv", type=float, default=3000.0, help="required dv [m/s] for payload objective")


def _design(a):
    from .engine import EngineDesign
    return EngineDesign(name=a.name, ox=a.ox, fuel=a.fuel, cycle=a.cycle, combustor=a.combustor, nozzle=a.nozzle,
                        thrust=a.thrust * 1e3, thrust_ref=a.thrust_ref, pc=a.pc * 1e5, of=a.of, eps=a.eps, lf=a.lf,
                        liner=a.liner, film_fraction=a.film, eta_pg=a.eta_pg, integration=a.integration,
                        eps_regen=a.eps_regen, max_exit_diameter=a.max_exit_diameter)


def _stage(a):
    from .mission import StageSpec
    if a.stage == "none":
        return None
    g = 1.62 if a.stage == "lander" else 9.80665
    return StageSpec(kind=a.stage, propellant_mass=a.prop_mass * 1e3, payload_mass=a.payload * 1e3,
                     twr_min=a.twr, dv_required=a.dv, g_ref=g)


def _fmt_summary(s):
    lines = []
    for k, v in s.items():
        if isinstance(v, float):
            v = f"{v:,.4g}"
        lines.append(f"  {k:24s} {v}")
    return "\n".join(lines)


def cmd_analyze(a):
    from .engine import evaluate
    from .mission import stage_performance
    res = evaluate(_design(a))
    print(f"== {res.design.name}: {res.design.ox}/{res.design.fuel} {res.design.cycle} ==")
    print(_fmt_summary(res.summary()))
    print("  mass breakdown [kg]:", {k: round(v) for k, v in res.mass.as_dict().items()})
    print("  efficiencies:", {k: round(float(v), 4) for k, v in res.efficiencies.items()})
    for n in res.notes:
        print("  note:", n)
    st = _stage(a)
    if st:
        sp = stage_performance(res, st)
        print(f"  stage: Isp_eff={sp.isp_eff:.1f}s engines={sp.n_engines:.2f} dv={sp.dv:.0f} m/s "
              f"payload@{st.dv_required:.0f}m/s={(sp.payload_for_dv or 0)/1e3:.1f} t")
    if a.json:
        from .api import clean
        json.dump(clean(res.summary()), open(a.json, "w"), indent=1)


def cmd_validate(a):
    from .api import validate_json
    rows = validate_json()
    print(f"{'engine':12s} {'Isp_vac':>16s} {'Isp_sl':>16s} {'mass kg':>16s} {'T/W':>6s} {'Twall':>6s}")
    for r in rows:
        def pair(m, ref):
            return f"{m:7.1f}/{ref:<7.1f}" if (m is not None and ref) else (f"{m:7.1f}/{'-':7s}" if m else " " * 16)
        print(f"{r['engine']:12s} {pair(r['isp_vac'], r['isp_vac_ref'])} {pair(r['isp_sl'], r['isp_sl_ref'])} "
              f"{pair(r['mass'], r['mass_ref'])} {r['twr']:6.1f} {r['wall_T'] or 0:6.0f}")
        errs = [abs(r[k] / r[k + "_ref"] - 1) for k in ("isp_vac", "isp_sl", "mass") if r.get(k) and r.get(k + "_ref")]
        r["max_err"] = max(errs)
    print("model/actual; max relative error per engine:", {r["engine"]: f"{100*r['max_err']:.1f}%" for r in rows})


def cmd_optimize(a):
    from .optimize import Problem, optimize
    prob = Problem(_design(a), objective=a.objective, stage=_stage(a))
    print("bounds:", prob.default_bounds())
    r = optimize(prob, n_explore=a.explore, maxiter=a.maxiter, verbose=True)
    print(f"\n{r.n_evals} evaluations in {r.wall_time:.0f}s")
    print(_fmt_summary({k: v for k, v in r.record.items() if not isinstance(v, (list, dict))}))
    if a.json:
        from .api import clean
        json.dump(clean({"record": r.record, "history": r.history, "samples": r.samples}), open(a.json, "w"))


def cmd_trade(a):
    from .api import clean
    from .optimize import trade_study, architectures
    st = _stage(a)
    archs = architectures(st.kind if st else "upper", include_frontier=not a.no_frontier)
    print(f"Trade study: {len(archs)} architectures, objective={a.objective}\n")
    res = trade_study(_design(a), st, archs, objective=a.objective, maxiter=a.maxiter, n_explore=a.explore)
    print("\nRANKING")
    for i, r in enumerate(res, 1):
        print(f"{i:2d}. {r['architecture']:38s} {a.objective}={r['objective']:12.1f} "
              f"{'OK ' if r['feasible'] else 'INF'} Pc={r['pc_bar']:5.0f} O/F={r['of']:.2f} eps={r['eps']:5.1f} "
              f"Isp={r['isp_sl_s']:.0f}/{r['isp_vac_s']:.0f}s T/W={r['twr_vac']:.0f}")
    if a.json:
        json.dump(clean({"objective": a.objective, "stage": st.__dict__ if st else None, "ranking": res}),
                  open(a.json, "w"))
        print("wrote", a.json)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="rocketlab", description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("analyze"); _design_args(p); _stage_args(p); p.add_argument("--json")
    p.set_defaults(fn=cmd_analyze)
    p = sub.add_parser("validate"); p.set_defaults(fn=cmd_validate)
    for name, fn in (("optimize", cmd_optimize), ("trade", cmd_trade)):
        p = sub.add_parser(name); _design_args(p); _stage_args(p)
        p.add_argument("--objective", default="payload",
                       choices=["payload", "stage_dv", "isp_vac", "isp_sl", "isp_traj", "twr"])
        p.add_argument("--maxiter", type=int, default=30)
        p.add_argument("--explore", type=int, default=128)
        p.add_argument("--json")
        if name == "trade":
            p.add_argument("--no-frontier", action="store_true")
        p.set_defaults(fn=fn)
    p = sub.add_parser("serve"); p.add_argument("--port", type=int, default=8765); p.add_argument("--host", default="127.0.0.1")
    p.set_defaults(fn=lambda a: __import__("rocketlab.server", fromlist=["serve"]).serve(a.host, a.port))
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    sys.exit(main())

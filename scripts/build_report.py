"""Build a self-contained HTML trade-study report from results/trade_*.json."""
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rocketlab.api import clean, evaluate_json, validate_json  # noqa: E402

KEEP = ("architecture", "propellants", "cycle", "combustor", "nozzle", "objective", "feasible", "violations", "pc_bar",
        "pc_eff_bar", "of", "eps", "isp_sl_s", "isp_vac_s", "twr_vac", "mass_kg", "max_wall_T_K", "wall_T_limit_K",
        "max_heat_flux_MWm2", "shaft_power_MW", "stage_isp", "n_engines", "throat_diam_m", "exit_diam_m",
        "length_m", "film_fraction", "stage_dry", "tank_volume", "stage_gross", "thrust_vac_kN", "thrust_sl_kN", "Tc_K", "pump_p_ox_bar", "pump_p_fuel_bar")


def study(name):
    p = ROOT / "results" / f"trade_{name}.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    rows = [{k: r.get(k) for k in KEEP} for r in d["ranking"]]
    best = next((r for r in d["ranking"] if r["feasible"]), d["ranking"][0])
    base = dict(d["base"])
    base.update(best["arch"])
    base.update(pc=best["pc_bar"] * 1e5, of=best["of"], eps=best["eps"], film_fraction=best.get("film_fraction", 0.0),
                name=best["architecture"])
    detail = evaluate_json(base, d["stage"])
    detail.pop("design", None)
    return {"stage": d["stage"], "rows": rows, "best": detail, "wall_time_s": d.get("wall_time_s"),
            "base_thrust_kN": d["base"]["thrust"] / 1e3, "thrust_ref": d["base"]["thrust_ref"]}


CYC = {"gas_generator": "gas-generator", "or_staged": "ox-rich staged", "fr_staged": "fuel-rich staged",
       "ffsc": "full-flow staged", "expander": "expander", "electric": "electric-pump"}


def nice(r):
    s = f"{r['propellants'].replace('LCH4', 'CH4')} {CYC.get(r['cycle'], r['cycle'])}"
    if r["combustor"] == "rde":
        s += " RDE"
    if r["nozzle"] == "aerospike":
        s += " aerospike"
    return s


def _plain(r):
    return r["combustor"] == "conventional" and r["nozzle"] == "bell"


def _best(rows, pred):
    c = [r for r in rows if r["feasible"] and pred(r)]
    return max(c, key=lambda r: r["objective"]) if c else None


def findings(data):
    out = []
    B = data.get("booster")
    if B:
        rows = B["rows"]
        w = rows[0]
        second = rows[1]
        dense = _best(rows, lambda r: "LH2" not in r["propellants"])
        out.append({"title": "Booster: hydrogen wins on payload, methane on dry mass",
                    "text": f"{nice(w)} delivers {w['objective']/1e3:,.0f} t, {100*(w['objective']/dense['objective']-1):.0f}% more "
                            f"than the best dense-propellant engine ({nice(dense)}, {dense['objective']/1e3:,.0f} t). "
                            f"It needs {w['tank_volume']/dense['tank_volume']:.1f}x the tank volume and "
                            f"{w['stage_dry']/dense['stage_dry']:.1f}x the stage dry mass. For a reusable, cost-driven booster "
                            f"the methane engine is the better point on the payload versus dry-mass front."})
        best_cyc = {}
        for prop in ("LOX/LH2", "LOX/LCH4", "LOX/RP-1"):
            b = _best(rows, lambda r, prop=prop: r["propellants"] == prop and _plain(r))
            nxt = _best(rows, lambda r, prop=prop, b=b: r["propellants"] == prop and _plain(r) and r["cycle"] != b["cycle"])
            best_cyc[prop] = (b, nxt)
        ff = [p for p, (b, _) in best_cyc.items() if b["cycle"] == "ffsc"]
        gaps = ", ".join(f"{p.split('/')[1].replace('LCH4', 'CH4')} +{100*(b['objective']/n['objective']-1):.1f}%"
                         for p, (b, n) in best_cyc.items() if b["cycle"] == "ffsc")
        out.append({"title": "Full-flow staged combustion is the best cycle" + (" for every propellant" if len(ff) == 3 else ""),
                    "text": f"Payload margin of FFSC over the next-best cycle: {gaps}. Margins this small are inside the model's "
                            f"uncertainty. The stronger argument is operating margin: with both turbines running at the lowest "
                            f"temperatures, FFSC reaches the highest chamber pressure the liner allows."})
        rp = _best(rows, lambda r: "RP-1" in r["propellants"] and _plain(r))
        ch = _best(rows, lambda r: "LCH4" in r["propellants"] and _plain(r))
        gg = _best(rows, lambda r: "RP-1" in r["propellants"] and _plain(r) and r["cycle"] == "gas_generator")
        if rp and ch and gg:
            gain = 100 * (rp["objective"] / gg["objective"] - 1)
            out.append({"title": "Kerosene is capped by coking",
                        "text": f"The best RP-1 design ({nice(rp)}) runs at {rp['pc_bar']:.0f} bar against {ch['pc_bar']:.0f} bar "
                                f"for methane, because the 650 K coolant-side coking limit binds first. Closing the cycle is still "
                                f"worth {gain:.1f}% payload over the RP-1 gas generator, yet the best kerosene engine trails methane "
                                f"by {100*(1-rp['objective']/ch['objective']):.0f}%."})
    rde_p = ROOT / "results" / "rde_breakeven.json"
    if B and rde_p.exists():
        rde = json.loads(rde_p.read_text())
        conv = _best(B["rows"], lambda r: r["propellants"] == "LOX/LCH4" and r["cycle"] == "ffsc" and r["combustor"] == "conventional" and r["nozzle"] == "bell")
        pts = [(x["eta_pg"], x["payload"]) for x in rde if x["feasible"]]
        be = None
        for (e0, p0), (e1, p1) in zip(pts, pts[1:]):
            if p0 < conv["objective"] <= p1:
                be = e0 + (conv["objective"] - p0) / (p1 - p0) * (e1 - e0)
        txt = ", ".join(f"{p/1e3:,.0f} t at {e:.0%}" for e, p in pts)
        tw = max(x["twr_vac"] for x in rde)
        pw = min(x["shaft_power_MW"] for x in rde)
        if be:
            title = "Rotating detonation needs most of its ideal pressure gain"
            lead = f"Break-even is at about {be:.0%} of the Fickett-Jacobs ideal. "
        else:
            title = "Rotating detonation is limited by heat flux, not pressure gain"
            lead = ("More pressure gain does not buy payload: it shrinks the throat, raises mass flux and wall heat flux, "
                    "and the optimiser pays for the extra cooling with film coolant and Isp. ")
        out.append({"title": title,
                    "text": f"Methane RDE booster payload versus realised pressure gain: {txt}; conventional full-flow staged "
                            f"combustion delivers {conv['objective']/1e3:,.0f} t. " + lead +
                            f"The RDE still gives the lightest engine (T/W up to {tw:.0f}) on as little as {pw:.0f} MW of pump "
                            f"power. Chamber heat rejection and combustion efficiency are the levers to develop, not the "
                            f"detonation gain itself."})
        data["rde"] = rde
    U = data.get("upper")
    if U:
        rows = U["rows"]
        w = rows[0]
        dense = _best(rows, lambda r: "LH2" not in r["propellants"])
        out.append({"title": "Upper stage: " + ("hydrogen with a large nozzle" if "LH2" in w["propellants"] else nice(w)),
                    "text": f"{nice(w)} leads at {w['objective']/1e3:,.1f} t payload (Isp {w['isp_vac_s']:.0f} s, "
                                f"exit {w['exit_diam_m']:.2f} m). The best non-hydrogen option, {nice(dense)}, delivers "
                                f"{dense['objective']/1e3:,.1f} t. At this scale engine mass matters little and Isp dominates."})
    return out


if __name__ == "__main__":
    data = {"booster": study("booster"), "upper": study("upper"), "validation": validate_json()}
    data["findings"] = findings(data)
    data = clean(data)
    tpl = (ROOT / "scripts" / "report_template.html").read_text()
    out = ROOT / "results" / "report.html"
    out.write_text(tpl.replace("/*__DATA__*/null", json.dumps(data)))
    print("wrote", out, f"{out.stat().st_size/1e3:.0f} kB")

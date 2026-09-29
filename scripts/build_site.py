"""Build the static GitHub Pages site (browser-run dashboard + trade-study report).

    python scripts/build_site.py [out_dir=_site]

The dashboard runs the unmodified rocketlab package in the browser via Pyodide; this script ships the
package source plus the pre-computed thermochemistry maps and coolant property tables it needs.
"""
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "_site").resolve()
CACHE = OUT / "py" / "cache"
os.environ["ROCKETLAB_CACHE"] = str(CACHE)   # must be set before rocketlab is imported
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

HEAD = """<meta name="description" content="RocketLab: liquid rocket engine simulation and design optimisation, running in your browser.">
<meta property="og:title" content="RocketLab — rocket engine design platform">
<meta property="og:description" content="Equilibrium thermochemistry, regenerative cooling, power cycles, rotating detonation and multi-objective optimisation.">"""


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "py" / "rocketlab").mkdir(parents=True)
    (OUT / "data").mkdir()
    web = ROOT / "rocketlab" / "web"

    # dashboard in static mode
    html = (web / "index.html").read_text()
    html = html.replace("<title>", HEAD + "\n<title>", 1)
    i = html.rindex("<script>")
    html = html[:i] + "<script>window.ROCKETLAB_STATIC = true;</script>\n" + html[i:]
    (OUT / "index.html").write_text(html)
    shutil.copy(web / "worker.js", OUT / "worker.js")

    # python package
    files = []
    for p in sorted((ROOT / "rocketlab").glob("*.py")):
        shutil.copy(p, OUT / "py" / "rocketlab" / p.name)
        files.append(f"rocketlab/{p.name}")

    # thermochemistry maps + coolant tables (built with the full solver, cached into the site)
    from rocketlab.api import WEB_PAIRS
    from rocketlab.fluids import fluid
    from rocketlab.perfmap import get_map
    for ox, fu in WEB_PAIRS:
        get_map(ox, fu, verbose=True)
    for k in ("H2", "CH4", "RP1"):
        fluid(k)
    files += [f"cache/{p.name}" for p in sorted(CACHE.glob("*.npz"))]
    (OUT / "py" / "manifest.json").write_text(json.dumps(files))

    # precomputed trade studies + full report
    trades = {}
    for name, blurb in (("booster", "3,400 t propellant, 1,500 t above, lift-off T/W 1.4, Δv 3,000 m/s, 2.3 MN sea-level engines, no separation at 60% throttle."),
                        ("upper", "120 t propellant, Δv 5,500 m/s, 450 kN vacuum engines, nozzle exit ≤ 3.0 m, ε ≤ 400.")):
        p = ROOT / "results" / f"trade_{name}.json"
        if p.exists():
            d = json.loads(p.read_text())
            keep = ("architecture", "propellants", "objective", "feasible", "violations", "pc_bar", "of", "eps",
                    "isp_sl_s", "isp_vac_s", "twr_vac", "mass_kg", "max_wall_T_K")
            trades[name] = {"blurb": blurb, "rows": [{k: r.get(k) for k in keep} for r in d["ranking"]]}
    (OUT / "data" / "trades.json").write_text(json.dumps(trades))
    rep = ROOT / "results" / "report.html"
    if (ROOT / "results" / "trade_booster.json").exists():
        os.system(f'"{sys.executable}" "{ROOT / "scripts" / "build_report.py"}"')
    if rep.exists():
        body = rep.read_text()
        (OUT / "report.html").write_text(
            '<!doctype html>\n<html lang="en"><head><meta charset="utf-8">\n'
            '<meta name="viewport" content="width=device-width, initial-scale=1">\n' + body.split("</style>", 1)[0]
            + "</style>\n</head><body>\n" + body.split("</style>", 1)[1] + "\n</body></html>\n")
    (OUT / ".nojekyll").write_text("")
    print(f"site built in {OUT}: {sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file())/1e6:.1f} MB")


if __name__ == "__main__":
    main()

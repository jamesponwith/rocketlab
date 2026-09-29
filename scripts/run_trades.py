"""Run the reference trade studies (heavy booster + upper stage) and save JSON results.

    python scripts/run_trades.py [booster|upper|all] [--quick]
"""
import json
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rocketlab.api import clean  # noqa: E402
from rocketlab.engine import EngineDesign  # noqa: E402
from rocketlab.mission import StageSpec  # noqa: E402
from rocketlab.optimize import architectures, trade_study  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results"

STUDIES = {
    "booster": dict(
        base=EngineDesign(name="booster", thrust=2.3e6, thrust_ref="sl", liner="GRCop-42", integration=0.45),
        stage=StageSpec(kind="booster", propellant_mass=3400e3, payload_mass=1500e3, twr_min=1.4, dv_required=3000.0),
        bounds={"film_fraction": (0.0, 0.05)}),
    "upper": dict(
        base=EngineDesign(name="upper", thrust=450e3, thrust_ref="vac", liner="GRCop-42", integration=0.45,
                          max_exit_diameter=3.0, extension="C-SiC", burn_time=400.0),
        stage=StageSpec(kind="upper", propellant_mass=120e3, payload_mass=25e3, twr_min=0.8, dv_required=5500.0),
        bounds={"film_fraction": (0.0, 0.05)}),
}


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else "all"
    quick = "--quick" in sys.argv
    OUT.mkdir(exist_ok=True)
    for name, cfg in STUDIES.items():
        if which not in ("all", name):
            continue
        t0 = time.time()
        archs = architectures(cfg["stage"].kind)
        print(f"=== {name}: {len(archs)} architectures ===", flush=True)
        res = trade_study(cfg["base"], cfg["stage"], archs, objective="payload",
                          maxiter=8 if quick else 30, n_explore=48 if quick else 160, extra_bounds=cfg["bounds"])
        payload = {"study": name, "objective": "payload", "stage": cfg["stage"].__dict__,
                   "base": cfg["base"].__dict__, "ranking": res, "wall_time_s": time.time() - t0}
        (OUT / f"trade_{name}.json").write_text(json.dumps(clean(payload)))
        print(f"saved results/trade_{name}.json in {time.time()-t0:.0f}s", flush=True)

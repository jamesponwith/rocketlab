"""How much detonation pressure gain must an RDRE realise to beat the conventional engine?

Optimises the methane FFSC + RDE booster at several realisation factors eta_pg and
saves the payload curve to results/rde_breakeven.json.
"""
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rocketlab.api import clean  # noqa: E402
from rocketlab.optimize import Problem, optimize  # noqa: E402
from run_trades import STUDIES  # noqa: E402

if __name__ == "__main__":
    cfg = STUDIES["booster"]
    rows = []
    for eta in (0.35, 0.6, 0.85, 1.0):
        base = cfg["base"].with_(ox="LOX", fuel="LCH4", cycle="ffsc", combustor="rde", eta_pg=eta)
        prob = Problem(base, objective="payload", stage=cfg["stage"], bounds=dict(cfg["bounds"]))
        r = optimize(prob, n_explore=96, maxiter=15)
        rec = r.record
        rows.append({"eta_pg": eta, "payload": rec["objective"], "feasible": rec["feasible"], "pc_bar": rec["pc_bar"],
                     "pc_eff_bar": rec["pc_eff_bar"], "isp_vac_s": rec["isp_vac_s"], "isp_sl_s": rec["isp_sl_s"],
                     "twr_vac": rec["twr_vac"], "shaft_power_MW": rec["shaft_power_MW"]})
        print(rows[-1], flush=True)
    (ROOT / "results" / "rde_breakeven.json").write_text(json.dumps(clean(rows)))

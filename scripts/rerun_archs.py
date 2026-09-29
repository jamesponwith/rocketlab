"""Re-optimise selected architectures of a saved trade study and splice them back in (after a model fix).

    python scripts/rerun_archs.py booster aerospike
"""
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from rocketlab.api import clean  # noqa: E402
from rocketlab.engine import EngineDesign  # noqa: E402
from rocketlab.optimize import architectures, arch_label, trade_study  # noqa: E402
from run_trades import STUDIES  # noqa: E402

if __name__ == "__main__":
    study, match = sys.argv[1], sys.argv[2]
    cfg = STUDIES[study]
    p = ROOT / "results" / f"trade_{study}.json"
    d = json.loads(p.read_text())
    archs = [a for a in architectures(cfg["stage"].kind) if match in arch_label(a)]
    # seed from the saved optima of the same propellant pair
    new = trade_study(cfg["base"], cfg["stage"], archs, objective="payload", maxiter=30, n_explore=160,
                      extra_bounds=cfg["bounds"])
    for r in new:
        r.pop("samples", None); r.pop("history", None)
    keep = [r for r in d["ranking"] if r["architecture"] not in {arch_label(a) for a in archs}]
    d["ranking"] = sorted(keep + clean(new), key=lambda r: (not r["feasible"], -r["objective"]))
    p.write_text(json.dumps(clean(d)))
    print("spliced", [r["architecture"] for r in new])

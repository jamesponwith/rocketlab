"""Integrated-model validation against flight engines, plus optimiser and API smoke tests."""
import json

import pytest

from rocketlab import EngineDesign, StageSpec, evaluate, stage_performance
from rocketlab.api import evaluate_json, sweep_json
from rocketlab.optimize import Problem, optimize, pareto
from rocketlab.reference import REFERENCE_ENGINES


@pytest.mark.parametrize("name", list(REFERENCE_ENGINES))
def test_reference_engine(name):
    d, ref = REFERENCE_ENGINES[name]
    r = evaluate(d)
    assert r.isp_vac == pytest.approx(ref["isp_vac"], rel=0.02)
    if "isp_sl" in ref:
        assert r.isp_sl == pytest.approx(ref["isp_sl"], rel=0.02)
    assert r.mass.total == pytest.approx(ref["mass"], rel=0.15)
    assert r.cycle.feasible


def test_thrust_is_met():
    r = evaluate(EngineDesign(thrust=1e6, thrust_ref="vac", pc=150e5, cycle="gas_generator"))
    assert r.thrust_vac == pytest.approx(1e6, rel=1e-3)


def test_higher_pc_raises_isp_and_heat_flux():
    lo, hi = evaluate(EngineDesign(pc=120e5)), evaluate(EngineDesign(pc=300e5))
    assert hi.isp_sl > lo.isp_sl
    assert hi.cooling.max_q > lo.cooling.max_q


def test_rde_pressure_gain():
    conv = evaluate(EngineDesign(pc=80e5, eps=25))
    rde = evaluate(EngineDesign(pc=80e5, eps=25, combustor="rde", eta_pg=0.5))
    assert rde.pc_effective > 1.5 * conv.pc_effective


def test_aerospike_compensates_altitude():
    bell = evaluate(EngineDesign(eps=60, nozzle="bell", pc=250e5))
    spike = evaluate(EngineDesign(eps=60, nozzle="aerospike", pc=250e5))
    assert spike.isp_sl > bell.isp_sl
    assert spike.p_sep_sl == 0.0


def test_gas_generator_dump_penalty():
    gg = evaluate(EngineDesign(cycle="gas_generator", pc=150e5))
    sc = evaluate(EngineDesign(cycle="ffsc", pc=150e5))
    assert gg.mdot_dump > 0 and gg.isp_vac < sc.isp_vac


def test_stage_model():
    r = evaluate(EngineDesign())
    sp = stage_performance(r, StageSpec(dv_required=3000))
    assert 3000 < sp.dv < 6000 and sp.payload_for_dv > 1e5


def test_optimizer_finds_feasible_improvement():
    prob = Problem(EngineDesign(), objective="payload", stage=StageSpec(dv_required=3000))
    res = optimize(prob, n_explore=48, maxiter=4, workers=2, polish=False)
    assert res.record["feasible"]
    feasible = [s for s in res.samples if s.get("feasible")]
    assert res.record["objective"] >= max(s["objective"] for s in feasible) - 1e-6
    assert len(pareto(res.samples)) >= 1


def test_api_json_roundtrip():
    out = evaluate_json({"pc": 200, "nozzle": "aerospike"}, {"kind": "booster", "dv_required": 3000})
    json.dumps(out, allow_nan=False)
    sw = sweep_json({"pc": 200e5}, "eps", [20, 30])
    assert len(sw["rows"]) == 2

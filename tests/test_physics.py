"""Physics validation tests: thermochemistry, detonation, fluids, nozzles, cycles."""
import numpy as np
import pytest

from rocketlab import propellants as pr
from rocketlab.cycles import CycleInputs, analyze_cycle
from rocketlab.detonation import cj_state
from rocketlab.equilibrium import EquilibriumSolver, adiabatic_flame
from rocketlab.fluids import fluid
from rocketlab.nozzle import aerospike_contour, rao_angles, thrust_chamber_contour
from rocketlab.performance import mach_from_area, mach_from_area_vec, rocket
from rocketlab.perfmap import get_map
from rocketlab.species import ideal_gas_h


@pytest.mark.parametrize("sp,hf", [("H2O", -241.826), ("CO2", -393.51), ("OH", 39.35), ("CH4", -74.6), ("NO", 91.27)])
def test_formation_enthalpy(sp, hf):
    assert ideal_gas_h(sp, 298.15) / 1e3 == pytest.approx(hf, abs=0.3)


@pytest.mark.parametrize("ox,fu,of,Tc", [("LOX", "LH2", 6.0, 3530), ("LOX", "LCH4", 3.5, 3610), ("LOX", "RP-1", 2.6, 3725)])
def test_flame_temperature_matches_cea(ox, fu, of, Tc):
    st = adiabatic_flame(pr.mix(pr.get(ox), pr.get(fu), of), 100e5)
    assert st.T == pytest.approx(Tc, rel=0.01)


def test_element_conservation():
    m = pr.mix(pr.get("N2O4"), pr.get("MMH"), 2.0)
    s = EquilibriumSolver(m.b0)
    st = s.solve("HP", P=50e5, h=m.h0)
    assert np.allclose(s.A @ st.n, s.b0, rtol=1e-6)


@pytest.mark.parametrize("case,isp", [(("LOX", "LH2", 6.0, 206.4e5, 69.5), 463.0), (("LOX", "LCH4", 3.6, 100e5, 40), 368.8),
                                      (("LOX", "RP-1", 2.56, 68.9e5, 16), 338.1)])
def test_ideal_isp_matches_cea(case, isp):
    assert rocket(*case).isp_vac == pytest.approx(isp, rel=0.005)


def test_frozen_below_shifting():
    c = ("LOX", "LH2", 6.0, 100e5, 50)
    assert rocket(*c, flow="frozen").isp_vac < rocket(*c).isp_vac


def test_condensed_carbon_in_fuel_rich_kerosene():
    m = pr.mix(pr.get("LOX"), pr.get("RP-1"), 0.4)
    st = EquilibriumSolver(m.b0).solve("HP", P=100e5, h=m.h0, T=1200.0)
    assert st.condensed_mass_fraction > 0.2
    assert 1000 < st.T < 1500


def test_perfmap_interpolation_accuracy():
    m = get_map("LOX", "LCH4", verbose=False)
    for of, pc, eps in [(3.6, 100e5, 40), (3.2, 250e5, 33), (2.9, 50e5, 150)]:
        assert m(of, pc, eps).isp_vac == pytest.approx(rocket("LOX", "LCH4", of, pc, eps).isp_vac, rel=1e-3)


@pytest.mark.parametrize("fu,of,D,P_atm,T", [("GH2", 7.937, 2836, 18.8, 3680), ("GCH4", 3.99, 2392, 29.6, 3727)])
def test_chapman_jouguet(fu, of, D, P_atm, T):
    cj = cj_state("GOX", fu, of, 101325.0)
    assert cj.D == pytest.approx(D, rel=0.01)
    assert cj.P / 101325 == pytest.approx(P_atm, rel=0.03)
    assert cj.T == pytest.approx(T, rel=0.01)
    assert cj.pgr_ideal > 1.0


def test_mach_area_inversion():
    for e in (1.5, 10, 100):
        assert mach_from_area_vec(np.array([e]), 1.2, True)[0] == pytest.approx(mach_from_area(e, 1.2), rel=1e-4)


@pytest.mark.parametrize("key,T,P,rho", [("H2", 50, 150e5, 57.0), ("H2", 300, 150e5, 11.3), ("CH4", 115, 150e5, 425.0),
                                         ("CH4", 400, 150e5, 76.0)])
def test_coolant_density_vs_nist(key, T, P, rho):
    assert fluid(key).density(T, P) == pytest.approx(rho, rel=0.06)


def test_fluid_table_matches_direct():
    ft, ex = fluid("CH4"), fluid("CH4", False)
    assert ft.props(250, 300e5)["cp"] == pytest.approx(ex.props(250, 300e5)["cp"], rel=0.01)


def test_contour_geometry():
    c = thrust_chamber_contour(0.1, 40, lstar=1.0, contraction=3.0)
    assert c.area_ratio[-1] == pytest.approx(40, rel=1e-6)
    assert c.r[c.i_throat] == pytest.approx(0.1, rel=1e-6)
    tn, te = rao_angles(40, 0.8)
    assert 30 < tn < 36 and 5 < te < 9
    x, r, L = aerospike_contour(0.5, 40, 1.2)
    assert r.max() <= 0.5 + 1e-12 and np.all(np.diff(r) <= 1e-12) and x[-1] > 0   # radius shrinks along the plug
    xf, rf, _ = aerospike_contour(0.5, 40, 1.2, truncation=0.0)
    assert rf[-1] < 0.02 * 0.5 and L > 2 * 0.5          # ideal spike closes on the axis, several lip radii long


@pytest.mark.parametrize("cyc,ox,fu,pc,mo,mf", [
    ("gas_generator", "LOX", "RP-1", 97e5, 200, 85), ("or_staged", "LOX", "RP-1", 257e5, 906, 344),
    ("fr_staged", "LOX", "LH2", 206e5, 440, 73), ("ffsc", "LOX", "LCH4", 300e5, 510, 140),
    ("expander", "LOX", "LH2", 44e5, 19, 4.2)])
def test_reference_cycles_close(cyc, ox, fu, pc, mo, mf):
    r = analyze_cycle(cyc, CycleInputs(ox, fu, pc, mo, mf, dp_cool=0.15 * pc,
                                       coolant_T_out=250 if fu == "LH2" else 400))
    assert r.feasible
    assert r.p_pump_ox > pc and r.p_pump_fuel > pc


def test_expander_runs_out_of_power_at_high_pc():
    r = analyze_cycle("expander", CycleInputs("LOX", "LH2", 200e5, 19, 4.2, dp_cool=30e5, coolant_T_out=200))
    assert not r.feasible

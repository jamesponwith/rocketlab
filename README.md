# RocketLab: liquid rocket engine simulation & design optimisation

RocketLab is a physics-based platform for designing and optimising liquid rocket engines, including frontier
concepts: full-flow staged combustion, rotating detonation combustors, aerospikes and additively
manufactured GRCop-42 regenerative liners. It couples every discipline that sets an engine's real
performance, so the optimiser cannot "win" by violating physics somewhere else.

```
thermochemistry ─► nozzle & losses ─► sizing ─► contour ─► regen cooling ◄─► power cycle ─► mass ─► stage Δv / payload
   (Gibbs)          (CEA-class)                 (Rao/Angelino)  (Bartz + real fluid)   (turbomachinery)        (optimiser)
```

**Live:** https://jamesponwith.github.io/rocketlab/ runs the same Python physics in your browser through
Pyodide (Design, sweeps, validation and optimisation). The architecture trade studies are precomputed; the full report
is at https://jamesponwith.github.io/rocketlab/report.html.

## Quick start

```bash
python -m venv .venv && .venv/bin/pip install numpy scipy pytest
.venv/bin/python -m rocketlab serve            # web dashboard at http://127.0.0.1:8765
.venv/bin/python -m rocketlab validate         # model vs RS-25, RD-180, Merlin, RL10, Raptor, Vulcain
.venv/bin/python -m rocketlab analyze --fuel LCH4 --cycle ffsc --pc 300 --of 3.6 --eps 34
.venv/bin/python -m rocketlab analyze --combustor rde --pc 80 --eps 30          # rotating detonation
.venv/bin/python -m rocketlab optimize --cycle ffsc --stage booster --objective payload
.venv/bin/python -m rocketlab trade --stage upper --prop-mass 120 --payload 25 --dv 5500 --thrust 450 --thrust-ref vac
.venv/bin/python scripts/run_trades.py all     # reference booster + upper-stage trade studies -> results/
.venv/bin/python -m pytest tests               # 44 validation / regression tests
.venv/bin/python scripts/build_site.py _site   # static browser build (what GitHub Pages serves)
```

The first run builds thermochemistry maps with the full equilibrium solver (about 20 s per propellant pair, in
parallel) and caches them in `~/.cache/rocketlab`.

## Physics

| Module | Model |
|---|---|
| `species`, `equilibrium` | NASA 7-term polynomials; Gibbs minimisation by the NASA RP-1311 (CEA) element-potential Newton method for TP / HP / SP problems, with **condensed-phase carbon** (soot in fuel-rich kerosene gas generators) and analytic equilibrium derivatives (γs, cp,eq, sound speed). |
| `performance`, `perfmap` | Infinite-area-combustor rocket problem: shifting and frozen isentropic expansion, throat at u = a, exit by mass-flux ratio. Pre-computed (O/F, Pc, ε) maps give µs-to-ms queries with <0.05% interpolation error. |
| `nozzle` | Rao thrust-optimised parabolic bells, cones, L*-sized chambers, Angelino aerospike plugs with an altitude-compensation model, Schmucker separation checked at the deep-throttle point. |
| `fluids` | Peng-Robinson real-fluid H₂ / CH₄ / RP-1 (Peneloux-translated) through the pseudo-critical region; Jossi-Stiel-Thodos / Stiel-Thodos dense-fluid transport; tabulated for speed. |
| `cooling` | 1-D counter-flow regen march: Bartz gas side (σ correction, calibrated), fin-efficient lands, coolant-specific Nusselt laws (Taylor H₂, Pizzarelli CH₄, Sieder-Tate RP-1), throat-curvature enhancement, Haaland friction, film cooling, coking / decomposition limits, AM channel-width limits. |
| `cycles` | Pump/turbine power balance for pressure-fed, electric-pump (battery sized by burn time), gas-generator (dump Isp), expander (heat-pickup limited), fuel-rich / ox-rich staged and **full-flow staged combustion** (independent preburner pressure ratios). Preburner gas from equilibrium at the turbine temperature limit. |
| `detonation` | Chapman-Jouguet detonation (minimum-speed Rayleigh–Hugoniot with equilibrium products); rotating-detonation pressure gain as an equivalent available chamber pressure from the entropy deficit versus deflagration, with a realisation factor η_pg (0 = no gain, 1 = Fickett-Jacobs ideal; default 0.35). |
| `mass` | Liner and closeout-jacket pressure-vessel sizing along the contour, injector plate, radiation-cooled extensions, turbomachinery vs shaft power, and misc/plumbing with a technology-integration factor (1.0 legacy, 0.4 Raptor-2-class, 0.2 Merlin-class). |
| `engine` | Couples everything, including the loss chain (η_c*, divergence, boundary layer, finite-rate kinetics, film), multi-chamber layouts, and the cooling↔cycle pressure iteration. Returns constraint violations. |
| `mission` | Stage figure of merit: trajectory-averaged Isp, engine count set by lift-off T/W, tank mass from propellant density and tank pressure, then Δv or payload at a required Δv. |
| `optimize` | Latin-hypercube exploration → penalty-constrained differential evolution (parallel) → bounded Nelder-Mead polish; Pareto filtering; multi-architecture trade studies. |

## Validation (`python -m rocketlab validate`)

| Engine | Vacuum Isp, s (model / actual) | Sea-level Isp, s (model / actual) | Mass, kg (model / actual) |
|---|---|---|---|
| RS-25 | 449.1 / 452.3 | 369.1 / 366.0 | 3210 / 3177 |
| RD-180 | 341.5 / 338.4 | 314.9 / 311.3 | 4865 / 5480 |
| Merlin 1D | 313.2 / 311.0 | 283.2 / 282.0 | 444 / 470 |
| RL10B-2 | 463.9 / 465.5 | — | 265 / 301 |
| Raptor 2 | 353.2 / 347.0 | 331.5 / 327.0 | 1610 / 1630 |
| Vulcain 2 | 436.2 / 431.0 | 318.7 / 318.0 | 2052 / 2040 |

Isp is within 1.8% and mass within 12% for all six engines. Ideal Isp matches CEA within 0.5%, and
Chapman-Jouguet velocities for H₂/O₂ and CH₄/O₂ match the literature within 0.1%.

## Calibrations and known limits

These are engineering-fidelity models (conceptual and preliminary design), not CFD.

- **Empirical calibrations**, each tied to flight-engine data:
  - Bartz coefficient (×0.82) and throat-curvature enhancement.
  - Finite-rate kinetic loss correlation.
  - Separation knock-down for thrust-optimised bells (×0.7 on Schmucker).
  - Mass of plumbing and controls.
- **Fuel-rich hydrocarbon preburners** use equilibrium (with soot). Real kerosene gas generators are kinetically
  limited, so their gas-generator O/F is lower than in flight hardware. Turbine gas properties remain reasonable.
- **Rotating-detonation gain** is thermodynamic. η_pg represents unmodelled losses (mixing, parasitic
  deflagration, injector back-flow); lab rotating detonation rocket engines (RDREs) currently realise only part of
  the ideal gain. Chamber heat flux is scaled ×2.2 for the detonation annulus.
- **Coolant transport properties** near the pseudo-critical point are approximate (±15–20%).

## Reference trade-study results (`scripts/run_all.sh` → `results/`)

Each of 34 architectures was optimised for Pc, O/F, ε and film fraction under all constraints, then scored by stage payload.

| Stage | Optimum | Pc / O/F / ε | Isp (SL / vac) | Payload |
|---|---|---|---|---|
| Heavy booster (3,400 t propellant, Δv 3 km/s) | LOX/LH₂ full-flow staged | 317 bar / 5.52 / 64 | 401 / 448 s | 2,915 t |
| … best dense propellant | LOX/CH₄ full-flow staged | 353 bar / 3.69 / 90 | 322 / 370 s | 2,271 t (with 0.6× the dry mass) |
| Upper stage (120 t propellant, Δv 5.5 km/s, 3 m exit) | LOX/LH₂ full-flow staged | 124 bar / 6.81 / 399 | — / 469 s | 39.6 t |

Main conclusions:
- Full-flow staged combustion is the best cycle for every propellant, although its payload margin over the next-best cycle (0.3–1%) is within model uncertainty.
- Kerosene is capped by coking.
- A rotating-detonation booster limited by heat flux does not break even with conventional FFSC, even at the ideal detonation pressure gain, although it gives the lightest engine (T/W up to 194).

The full report is in `results/report.html`; rebuild it with `python scripts/build_report.py`.

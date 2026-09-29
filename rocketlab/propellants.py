"""Propellant definitions: elemental formula, enthalpy at injection state, and storage properties."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .species import ATOMIC_MASS, ELEMENTS, ideal_gas_h


@dataclass(frozen=True)
class Propellant:
    name: str
    formula: dict              # element -> atoms per formula unit
    h_f: float                 # J/mol of formula unit, at storage/injection state (CEA convention)
    T_storage: float           # K
    density: float             # kg/m^3 at storage
    role: str                  # 'ox' | 'fuel'
    coolant: str | None = None # key into fluids.COOLANTS if usable as regen coolant
    gaseous: bool = False
    notes: str = ""

    @property
    def mw(self):
        return sum(c * ATOMIC_MASS[e] for e, c in self.formula.items())

    @property
    def h_mass(self):
        return self.h_f / self.mw


def _gas(name, sp, formula, T, rho, role, coolant=None):
    return Propellant(name, formula, ideal_gas_h(sp, T), T, rho, role, coolant, gaseous=True)


PROPELLANTS = {
    # cryogenic
    "LOX":   Propellant("LOX", {"O": 2}, -12979.0, 90.17, 1141.0, "ox"),
    "LH2":   Propellant("LH2", {"H": 2}, -9012.0, 20.27, 70.8, "fuel", coolant="H2"),
    "LCH4":  Propellant("LCH4", {"C": 1, "H": 4}, -89233.0, 111.64, 422.6, "fuel", coolant="CH4",
                        notes="Liquid methane; subcooled densified variants reach ~450 kg/m^3"),
    # storable / hydrocarbon
    "RP-1":  Propellant("RP-1", {"C": 1, "H": 1.9423}, -24717.7, 298.15, 810.0, "fuel", coolant="RP1"),
    "C2H5OH": Propellant("C2H5OH", {"C": 2, "H": 6, "O": 1}, -277600.0, 298.15, 789.0, "fuel"),
    "N2O4":  Propellant("N2O4", {"N": 2, "O": 4}, -19564.0, 298.15, 1440.0, "ox"),
    "MMH":   Propellant("MMH", {"C": 1, "H": 6, "N": 2}, 54200.0, 298.15, 874.0, "fuel"),
    "N2H4":  Propellant("N2H4", {"N": 2, "H": 4}, 50630.0, 298.15, 1004.0, "fuel"),
    "H2O2":  Propellant("H2O2", {"H": 2, "O": 2}, -187780.0, 298.15, 1450.0, "ox", notes="98% HTP treated as pure"),
    "N2O":   Propellant("N2O", {"N": 2, "O": 1}, 82050.0 - 7500.0, 298.15, 745.0, "ox", notes="saturated liquid"),
    # gaseous (RDE / gas-gas injection after regen gasification)
    "GOX":   _gas("GOX", "O2", {"O": 2}, 300.0, 1.3, "ox"),
    "GH2":   _gas("GH2", "H2", {"H": 2}, 300.0, 0.08, "fuel"),
    "GCH4":  _gas("GCH4", "CH4", {"C": 1, "H": 4}, 300.0, 0.65, "fuel"),
}


@dataclass
class Mixture:
    """Elemental composition (mol element / kg) and specific enthalpy (J/kg) of a reactant blend."""
    b0: dict
    h0: float
    elements: list = field(default_factory=list)


def mix(ox: Propellant, fuel: Propellant, of_ratio: float, h_ox=None, h_fuel=None) -> Mixture:
    """Combine oxidiser and fuel at mixture ratio O/F (by mass).

    h_ox / h_fuel override the specific enthalpy [J/kg] (e.g. after regenerative heating).
    """
    wo = of_ratio / (1.0 + of_ratio)
    wf = 1.0 - wo
    b0 = {e: 0.0 for e in ELEMENTS}
    for p, w in ((ox, wo), (fuel, wf)):
        for e, c in p.formula.items():
            b0[e] += w * c / p.mw
    ho = ox.h_mass if h_ox is None else h_ox
    hf = fuel.h_mass if h_fuel is None else h_fuel
    b0 = {e: v for e, v in b0.items() if v > 0}
    return Mixture(b0=b0, h0=wo * ho + wf * hf, elements=list(b0))


def stoichiometric_of(ox: Propellant, fuel: Propellant) -> float:
    """Mass O/F for complete oxidation to CO2 + H2O + N2."""
    def valence(p):
        f = p.formula
        return 4 * f.get("C", 0) + f.get("H", 0) - 2 * f.get("O", 0)
    vo, vf = -valence(ox), valence(fuel)
    return (vf / fuel.mw) / (vo / ox.mw)


def bulk_density(ox: Propellant, fuel: Propellant, of_ratio: float) -> float:
    return (1.0 + of_ratio) / (of_ratio / ox.density + 1.0 / fuel.density)


def get(name) -> Propellant:
    try:
        return PROPELLANTS[name]
    except KeyError:
        raise KeyError(f"Unknown propellant {name!r}; choose from {sorted(PROPELLANTS)}") from None

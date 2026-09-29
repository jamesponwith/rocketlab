"""Liner / nozzle material library (engineering values)."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Material:
    name: str
    k: float          # thermal conductivity W/m/K (at ~600-800 K)
    rho: float        # kg/m^3
    T_max: float      # allowable hot-wall temperature [K] for reusable life
    sigma_y: float    # allowable stress at T_max [Pa] (design, incl. knock-down)
    E: float          # Young's modulus [Pa]
    alpha: float      # CTE [1/K]
    notes: str = ""


MATERIALS = {
    "GRCop-42": Material("GRCop-42 (AM Cu-Cr-Nb)", 320.0, 8790.0, 1000.0, 90e6, 110e9, 17.5e-6,
                         "NASA additively-manufactured liner; high conductivity, creep-resistant to ~1000 K"),
    "GRCop-84": Material("GRCop-84", 290.0, 8810.0, 1000.0, 100e6, 115e9, 17e-6),
    "NARloy-Z": Material("NARloy-Z (Cu-Ag-Zr)", 295.0, 9130.0, 810.0, 70e6, 110e9, 17.8e-6, "RS-25 main chamber liner"),
    "CuCrZr": Material("CuCrZr", 320.0, 8900.0, 800.0, 70e6, 118e9, 17.6e-6, "Vulcain / Raptor-class liner alloy"),
    "Inconel718": Material("Inconel 718", 22.0, 8190.0, 1000.0, 700e6, 170e9, 15e-6, "jacket / nozzle tubes"),
    "C103": Material("C-103 niobium", 42.0, 8850.0, 1650.0, 90e6, 90e9, 8e-6, "radiation-cooled extension (silicide coated)"),
    "C-SiC": Material("C/SiC ceramic matrix", 15.0, 2000.0, 1900.0, 150e6, 60e9, 3e-6, "radiation-cooled CMC extension"),
}
STRUCTURE = MATERIALS["Inconel718"]

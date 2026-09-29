"""Component-level engine mass model.

Thrust-chamber assembly from pressure-vessel sizing of liner + structural
jacket along the actual contour, injector as a pressure-loaded plate,
radiation/dump-cooled extensions by gauge, turbomachinery from shaft power
(cycles.turbopump_mass), plus valves/lines/controls/gimbal.  Calibrated to
RS-25, RD-180, Merlin 1D, RL10B-2 and Raptor within ~20%.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

from .materials import MATERIALS, STRUCTURE


@dataclass
class MassBreakdown:
    chamber: float = 0.0
    nozzle_regen: float = 0.0
    nozzle_extension: float = 0.0
    injector: float = 0.0
    turbomachinery: float = 0.0
    preburners_gg: float = 0.0
    valves_lines: float = 0.0
    controls_gimbal: float = 0.0
    plug: float = 0.0

    @property
    def total(self):
        return sum(asdict(self).values())

    def as_dict(self):
        d = asdict(self)
        d["total"] = self.total
        return d


def shell_mass(x, r, p_gas, p_cool, liner, wall, land_frac, channel_h, channel_w=1.5e-3, sf=1.5, t_min=1.0e-3):
    """Liner + closeout jacket mass along a contour segment.

    p_gas: local gas pressure array (hoop load on the jacket); p_cool: coolant
    pressure, reacted locally by the channel closeout spanning channel_w.
    """
    mat = MATERIALS[liner]
    ds = np.hypot(np.diff(x), np.diff(r))
    rm = 0.5 * (r[1:] + r[:-1])
    pg = 0.5 * (p_gas[1:] + p_gas[:-1])
    area = 2 * np.pi * rm * ds
    m_liner = mat.rho * area * (wall + land_frac * channel_h)
    t_hoop = sf * pg * (rm + wall + channel_h) / STRUCTURE.sigma_y
    t_close = channel_w * np.sqrt(0.5 * sf * p_cool / STRUCTURE.sigma_y)
    t_j = np.maximum(np.maximum(t_hoop, t_close), t_min)
    m_jacket = STRUCTURE.rho * area * t_j
    return float(np.sum(m_liner + m_jacket)) * 1.15   # manifolds / flanges


def local_gas_pressure(ar, i_throat, pc, gamma):
    """Isentropic wall pressure along the contour from area ratio."""
    from .performance import mach_from_area_vec
    M = mach_from_area_vec(ar, gamma, np.arange(len(ar)) > i_throat)
    return pc * (1 + (gamma - 1) / 2 * M * M) ** (-gamma / (gamma - 1))


def injector_mass(rc, pc, sf=1.5):
    # circular plate, clamped, uniform pressure (faceplate + manifold dome ~ 2.2x plate)
    sigma = STRUCTURE.sigma_y
    t = rc * np.sqrt(3 * (3 + 0.3) * sf * pc / (8 * sigma)) * 0.6
    return 2.2 * STRUCTURE.rho * np.pi * rc**2 * max(t, 3e-3)


def extension_mass(x, r, material, gauge=None):
    mat = MATERIALS[material]
    gauge = gauge or (0.8e-3 if material == "C103" else 1.8e-3)
    ds = np.hypot(np.diff(x), np.diff(r))
    area = 2 * np.pi * 0.5 * (r[1:] + r[:-1]) * ds
    return float(1.35 * mat.rho * gauge * np.sum(area))  # 35% for stiffening rings / manifold


def misc_mass(thrust, pc, integration=1.0):
    """Valves, ducts, manifolds, boost pumps, controller, harness, gimbal.

    Fitted to legacy engines (RS-25, Vulcain 2, RL10, RD-180): 2.86 F[kN]^0.86 kg.
    integration: 1.0 legacy; ~0.4 Raptor-2-class; ~0.2 Merlin-class minimalism.
    Returns (valves_lines, controls_gimbal).
    """
    m = integration * 2.86 * (thrust / 1e3) ** 0.86 * (pc / 150e5) ** 0.1
    return 0.6 * m, 0.4 * m

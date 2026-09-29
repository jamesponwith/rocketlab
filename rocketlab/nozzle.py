"""Thrust-chamber and nozzle geometry, divergence losses, separation, aerospike contours.

* Rao thrust-optimised parabolic (TOP) bell: Bezier approximation with
  inflection / exit angles interpolated from Rao's design charts.
* Conical nozzles with (1+cos a)/2 divergence factor.
* Combustion chamber sized by characteristic length L* and contraction ratio.
* Aerospike (plug) contour by Angelino's approximate method with
  altitude-compensating performance model.
* Separation: Schmucker criterion (conservative) and Summerfield.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .performance import mach_from_area

# Rao chart data (Huzel & Huang, Fig. 4-16): theta_n / theta_e [deg] vs area ratio for 60/80/90/100% bells
_RAO_EPS = np.array([3.5, 4, 5, 7, 10, 15, 20, 30, 40, 50, 70, 100, 200, 400])
_RAO_TN = {
    0.6: [25.5, 26.4, 27.8, 29.8, 31.6, 33.5, 34.8, 36.4, 37.5, 38.3, 39.5, 40.7, 42.8, 44.5],
    0.8: [21.5, 22.3, 23.6, 25.4, 27.2, 29.0, 30.2, 31.7, 32.7, 33.4, 34.5, 35.5, 37.3, 38.8],
    0.9: [19.9, 20.6, 21.8, 23.5, 25.2, 26.9, 28.0, 29.4, 30.3, 31.0, 32.0, 32.9, 34.6, 36.0],
    1.0: [18.5, 19.2, 20.3, 21.9, 23.4, 25.0, 26.1, 27.4, 28.2, 28.8, 29.8, 30.7, 32.2, 33.5],
}
_RAO_TE = {
    0.6: [17.0, 16.4, 15.4, 14.2, 13.1, 12.1, 11.5, 10.8, 10.3, 10.0, 9.6, 9.2, 8.6, 8.1],
    0.8: [13.8, 13.0, 11.8, 10.4, 9.3, 8.4, 7.8, 7.2, 6.8, 6.5, 6.1, 5.8, 5.2, 4.8],
    0.9: [11.2, 10.4, 9.3, 8.1, 7.0, 6.2, 5.7, 5.1, 4.8, 4.5, 4.2, 3.9, 3.4, 3.0],
    1.0: [9.0, 8.3, 7.3, 6.2, 5.3, 4.5, 4.0, 3.5, 3.2, 3.0, 2.7, 2.4, 2.0, 1.7],
}
# Divergence efficiency of TOP bells vs length fraction (lambda), weak eps dependence folded in
_LF = np.array([0.6, 0.7, 0.8, 0.9, 1.0])
_LAMBDA = np.array([0.9770, 0.9815, 0.9855, 0.9890, 0.9915])


def rao_angles(eps, lf):
    le = np.log(np.clip(eps, _RAO_EPS[0], _RAO_EPS[-1]))
    lfs = sorted(_RAO_TN)
    tn = [np.interp(le, np.log(_RAO_EPS), _RAO_TN[k]) for k in lfs]
    te = [np.interp(le, np.log(_RAO_EPS), _RAO_TE[k]) for k in lfs]
    lf = np.clip(lf, 0.6, 1.0)
    return float(np.interp(lf, lfs, tn)), float(np.interp(lf, lfs, te))


def bell_divergence_efficiency(lf):
    return float(np.interp(np.clip(lf, 0.6, 1.0), _LF, _LAMBDA))


def cone_divergence_efficiency(half_angle_deg):
    return 0.5 * (1 + np.cos(np.radians(half_angle_deg)))


@dataclass
class Contour:
    x: np.ndarray        # axial coordinate [m], throat at x=0
    r: np.ndarray        # wall radius [m]
    i_throat: int
    i_exit_chamber: int  # index where the cylindrical chamber ends
    kind: str

    @property
    def area_ratio(self):
        rt = self.r[self.i_throat]
        return (self.r / rt) ** 2

    def wetted_area(self, i0=0, i1=None):
        x, r = self.x[i0:i1], self.r[i0:i1]
        ds = np.hypot(np.diff(x), np.diff(r))
        return float(np.sum(2 * np.pi * 0.5 * (r[1:] + r[:-1]) * ds))

    @property
    def length(self):
        return float(self.x[-1] - self.x[0])


def chamber_geometry(rt, lstar, contraction, conv_half_angle=30.0):
    """Convergent section + cylinder sized to meet L* = Vc/At."""
    rc = rt * np.sqrt(contraction)
    b = np.radians(conv_half_angle)
    r1 = 1.5 * rt            # upstream throat radius of curvature
    r2 = 1.0 * rc            # chamber-to-cone blend radius (limited)
    r2 = min(r2, (rc - rt - r1 * (1 - np.cos(b))) / (1 - np.cos(b)) * 0.95) if rc > rt * 1.2 else 0.2 * rc
    # points: throat arc (r1) from angle -b to 0, straight cone, blend arc r2 into cylinder
    th = np.linspace(-b, 0, 25)
    xa, ra = r1 * np.sin(th), rt + r1 * (1 - np.cos(th))
    r_cone_end = rc - r2 * (1 - np.cos(b))
    x_cone_end = xa[0] - (r_cone_end - ra[0]) / np.tan(b)
    xc, rcn = np.linspace(x_cone_end, xa[0], 20), np.linspace(r_cone_end, ra[0], 20)
    th2 = np.linspace(0, b, 15)
    xb = x_cone_end - r2 * np.sin(b) + r2 * np.sin(th2)
    rb = rc - r2 * (1 - np.cos(th2))
    xconv = np.concatenate([xb, xc[1:], xa[1:]])
    rconv = np.concatenate([rb, rcn[1:], ra[1:]])
    vconv = float(np.pi * np.trapezoid(rconv**2, xconv))
    vc_required = lstar * np.pi * rt**2
    lcyl = max((vc_required - vconv) / (np.pi * rc**2), 0.3 * rc)
    xcyl = np.linspace(xconv[0] - lcyl, xconv[0], 20)
    x = np.concatenate([xcyl, xconv[1:]])
    r = np.concatenate([np.full(20, rc), rconv[1:]])
    return x, r, 19


def bell_contour(rt, eps, lf=0.8, n=120):
    tn, te = np.radians(rao_angles(eps, lf))
    re = rt * np.sqrt(eps)
    rd = 0.382 * rt
    th = np.linspace(0, tn, 20)
    xa, ra = rd * np.sin(th), rt + rd * (1 - np.cos(th))
    Nx, Ny = xa[-1], ra[-1]
    Ln = lf * (np.sqrt(eps) - 1) * rt / np.tan(np.radians(15))
    Ex, Ey = Ln, re
    m1, m2 = np.tan(tn), np.tan(te)
    c1, c2 = Ny - m1 * Nx, Ey - m2 * Ex
    Qx = (c2 - c1) / (m1 - m2)
    Qy = (m1 * c2 - m2 * c1) / (m1 - m2)
    t = np.linspace(0, 1, n)[1:]
    bx = (1 - t) ** 2 * Nx + 2 * (1 - t) * t * Qx + t**2 * Ex
    by = (1 - t) ** 2 * Ny + 2 * (1 - t) * t * Qy + t**2 * Ey
    return np.concatenate([xa, bx]), np.concatenate([ra, by]), (np.degrees(tn), np.degrees(te))


def cone_contour(rt, eps, half_angle=15.0, n=80):
    rd = 0.382 * rt
    a = np.radians(half_angle)
    th = np.linspace(0, a, 12)
    xa, ra = rd * np.sin(th), rt + rd * (1 - np.cos(th))
    re = rt * np.sqrt(eps)
    L = (re - ra[-1]) / np.tan(a)
    xs = np.linspace(xa[-1], xa[-1] + L, n)[1:]
    return np.concatenate([xa, xs]), np.concatenate([ra, ra[-1] + (xs - xa[-1]) * np.tan(a)])


def thrust_chamber_contour(rt, eps, lstar=1.0, contraction=4.0, kind="bell", lf=0.8, cone_angle=15.0) -> Contour:
    xc, rc, i_cyl = chamber_geometry(rt, lstar, contraction)
    if kind == "cone":
        xn, rn = cone_contour(rt, eps, cone_angle)
    else:
        xn, rn, _ = bell_contour(rt, eps, lf)
    x = np.concatenate([xc, xn[1:]])
    r = np.concatenate([rc, rn[1:]])
    return Contour(x, r, len(xc) - 1, i_cyl, kind)


def nozzle_length(rt, eps, lf=0.8):
    return lf * (np.sqrt(eps) - 1) * rt / np.tan(np.radians(15))


# ------------------------------------------------------------------ separation
def schmucker_separation_pressure(pc, gamma, eps, pa):
    """Return (separates?, p_sep) using Schmucker: p_sep/pa = (1.88 M_e - 1)^-0.64."""
    Me = mach_from_area(eps, gamma)
    pe = pc * (1 + (gamma - 1) / 2 * Me**2) ** (-gamma / (gamma - 1))
    psep = pa * (1.88 * Me - 1) ** -0.64
    return pe < psep, psep


def max_sea_level_eps(pc, gamma, pa=101325.0, margin=1.0):
    """Largest area ratio that stays attached at pa (Schmucker)."""
    lo, hi = 1.5, 400.0
    for _ in range(60):
        mid = np.sqrt(lo * hi)
        sep, _ = schmucker_separation_pressure(pc, gamma, mid, pa * margin)
        lo, hi = (lo, mid) if sep else (mid, hi)
    return lo


# -------------------------------------------------------------------- aerospike
def prandtl_meyer(M, g):
    a = np.sqrt((g + 1) / (g - 1))
    return a * np.arctan(np.sqrt((M**2 - 1) / a**2)) - np.arctan(np.sqrt(M**2 - 1))


def aerospike_contour(re, eps, gamma, truncation=0.7, n=160):
    """Angelino approximate plug contour for an annular aerospike with external expansion.

    re: outer lip radius [m]; truncation: fraction of the ideal plug length removed.
    Returns x, r of the plug surface (x from the lip plane) and the full ideal length.
    """
    Me = mach_from_area(eps, gamma)
    nue = prandtl_meyer(Me, gamma)
    M = np.linspace(1.0, Me, n)
    nu = prandtl_meyer(M, gamma)
    mu = np.arcsin(1 / M)
    area = (1 / M) * ((2 / (gamma + 1)) * (1 + (gamma - 1) / 2 * M**2)) ** ((gamma + 1) / (2 * (gamma - 1)))
    ang = nue - nu + mu
    # flow-normal area crossing the lip Mach line: pi (re^2 - r^2) sin(theta) / sin(mu) = A(M)
    # (throat may be inclined backwards, ang > 90 deg; the full-length plug tip reaches the axis)
    rr = np.sqrt(np.clip(1 - area * np.sin(ang) / (eps * np.sin(mu)), 0, 1)) * re
    xx = (re - rr) / np.tan(ang)
    L_full = xx[-1]
    keep = (xx <= (1 - truncation) * L_full if truncation > 0 else np.ones_like(xx, bool)) & (rr < re)
    return xx[keep], rr[keep], float(L_full)


def aerospike_isp(isp_vac_design, isp_ideal_at, pa, pe_design, eta_aero=0.975):
    """Altitude-compensating Isp model.

    Below design ambient (pa < pe_design) the plug behaves as a fixed nozzle;
    above it the free jet boundary adapts so the flow is near-ideally expanded
    (isp_ideal_at(pa) = optimum-expanded Isp at ambient pa).
    """
    return eta_aero * (isp_ideal_at(pa) if pa >= pe_design else isp_vac_design(pa))

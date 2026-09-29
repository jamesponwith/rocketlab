"""Regenerative cooling analysis of a thrust chamber (1-D marching).

Hot-gas side: Bartz (1957) correlation with boundary-layer property
correction sigma, adiabatic wall temperature with turbulent recovery factor.
Wall: 1-D conduction through the liner; lands treated as fins.
Coolant side: Dittus-Boelter with Taylor wall-to-bulk temperature correction,
real-fluid (Peng-Robinson) properties, Haaland friction for pressure drop.
Counter-flow: coolant enters at the regen/extension interface, exits at injector.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .fluids import fluid
from .materials import MATERIALS
from .performance import mach_from_area_vec
from .species import R_UNIV

LBM_IN_S_TO_PA_S = 17.858


@dataclass
class ChannelDesign:
    n_channels: int = 120
    land: float = 1.0e-3         # rib width [m]
    wall: float = 0.8e-3         # hot-wall thickness [m]
    h_throat: float = 2.5e-3     # channel height at throat [m]
    h_growth: float = 0.5        # H = h_throat * (r/rt)^h_growth
    h_max_factor: float = 3.0
    roughness: float = 6e-6      # m (AM: 1e-5 .. 3e-5)
    material: str = "GRCop-42"
    eps_regen: float | None = None  # regen-cooled up to this area ratio (None = whole nozzle)
    film_fraction: float = 0.0      # fraction of fuel injected as boundary-layer film coolant
    v_hold: float | None = None     # hold this coolant velocity along the jacket (channel height follows)
    bifurcate: bool = True          # double the channel count where channels exceed w_max_factor x throat width
    w_max_factor: float = 2.0


# Coolant-side Nusselt correlations: Nu = C Re^0.8 Pr^0.4 (Tb/Tw)^e
_NU = {"H2": (0.023, 0.55),    # Taylor / McCarthy-Wolf form for supercritical hydrogen
       "CH4": (0.0185, 0.1),   # Pizzarelli et al. supercritical methane
       "RP1": (0.027, 0.0)}    # Sieder-Tate-type for liquid kerosene (viscosity term ~1)


def film_effectiveness(film_fraction, ar, supersonic):
    """Fraction of (Taw - T_film) removed by a fuel film; decays in the supersonic nozzle."""
    if film_fraction <= 0:
        return 0.0
    eta0 = 1 - np.exp(-14.0 * film_fraction)
    return eta0 * (np.exp(-(ar - 1.0) / 4.0) if supersonic else 1.0)


@dataclass
class CoolingResult:
    x: np.ndarray
    r: np.ndarray
    q: np.ndarray            # W/m^2
    hg: np.ndarray
    Twg: np.ndarray
    Twc: np.ndarray
    Tb: np.ndarray
    Pc: np.ndarray
    velocity: np.ndarray
    Q_total: float           # W
    dT_coolant: float
    dP_coolant: float        # Pa
    T_out: float
    h_out: float             # coolant specific enthalpy at outlet J/kg
    h_in: float
    max_Twg: float
    max_q: float
    T_limit: float
    min_channel_width: float
    decomposition_margin: float
    notes: list = field(default_factory=list)

    @property
    def wall_margin(self):
        return self.T_limit - self.max_Twg

    @property
    def ok(self):
        return self.dP_coolant < 0.6 * self.Pc[-1] + 1 and self.wall_margin > 0 and self.min_channel_width > 0.5e-3 and self.decomposition_margin > 0


def auto_channels(rt, mdot_cool, coolant, p_in, T_in, w_throat=1.2e-3, land=1.0e-3, wall=0.8e-3,
                  v_target=None, **kw) -> ChannelDesign:
    """Size channel count and throat height for a target throat coolant velocity."""
    v_target = v_target or {"H2": 200.0, "CH4": 90.0, "RP1": 30.0}[coolant]
    n = int(2 * np.pi * (rt + wall + 1.5e-3) / (w_throat + land))
    n = max(n - n % 2, 24)
    fl = fluid(coolant)
    rho = fl.density(T_in + {"H2": 60.0, "CH4": 120.0, "RP1": 60.0}[coolant], p_in)
    H = mdot_cool / (rho * v_target * n * w_throat)
    H = float(np.clip(H, 0.8e-3, 12e-3))
    return ChannelDesign(n_channels=n, land=land, wall=wall, h_throat=H, v_hold=v_target, **kw)


def bartz_hg(dt, pc, cstar, mu, cp, pr, area_ratio, rc_throat, sigma):
    return (0.026 / dt**0.2 * (mu**0.2 * cp / pr**0.6) * (pc / cstar) ** 0.8 * (dt / rc_throat) ** 0.1
            * (1.0 / area_ratio) ** 0.9 * sigma)


BARTZ_CALIBRATION = 0.82  # Bartz over-predicts throat flux at high Pc (Pizzarelli 2016; RS-25/SSME data)


def analyze_cooling(contour, pc, cstar, Tc, gamma, M_mol, mdot_cool, coolant, T_in, p_in,
                    design: ChannelDesign, hg_factor=1.0, n_stations=90, chamber_hg_factor=1.0) -> CoolingResult:
    fl = fluid(coolant)
    mat = MATERIALS[design.material]
    x_all, r_all = contour.x, contour.r
    it = contour.i_throat
    rt = r_all[it]
    ar_all = (r_all / rt) ** 2
    end = len(x_all)
    if design.eps_regen is not None:
        sup = np.nonzero((np.arange(end) > it) & (ar_all > design.eps_regen))[0]
        if len(sup):
            end = sup[0] + 1
    x, r = x_all[:end], r_all[:end]
    if n_stations and len(x) > n_stations:
        # resample by arc length, keeping the exact throat station
        sarc = np.concatenate([[0], np.cumsum(np.hypot(np.diff(x), np.diff(r)))])
        s_new = np.unique(np.concatenate([np.linspace(0, sarc[-1], n_stations), [sarc[it]]]))
        x, r = np.interp(s_new, sarc, x), np.interp(s_new, sarc, r)
        it = int(np.argmin(np.abs(s_new - sarc[it])))
    ar = (r / rt) ** 2
    n = len(x)

    # gas properties (Bartz empirical viscosity)
    Mlb = M_mol * 1000.0
    mu_g = 46.6e-10 * Mlb**0.5 * (Tc * 1.8) ** 0.6 * LBM_IN_S_TO_PA_S
    Rg = R_UNIV / M_mol
    cp_g = gamma * Rg / (gamma - 1)
    pr_g = 4 * gamma / (9 * gamma - 5)
    rec = pr_g ** (1 / 3)
    dt = 2 * rt
    rc_throat = 0.5 * (1.5 * rt + 0.382 * rt)

    mach = mach_from_area_vec(ar, gamma, np.arange(n) > it)
    fac = 1 + (gamma - 1) / 2 * mach**2
    Taw = Tc * (1 + rec * (gamma - 1) / 2 * mach**2) / fac

    # march from nozzle end (coolant inlet) toward injector
    q = np.zeros(n); hg = np.zeros(n); Twg = np.zeros(n); Twc = np.zeros(n)
    Tb = np.zeros(n); Pc = np.zeros(n); vel = np.zeros(n)
    h = fl.enthalpy(T_in, p_in)
    h_in = h
    P = p_in
    T = T_in
    Q = 0.0
    wmin = np.inf
    k_w = mat.k
    Twg_guess = 600.0
    collapsed = False
    w_throat = 2 * np.pi * (rt + design.wall + 0.5 * design.h_throat) / design.n_channels - design.land
    n_split = 0
    for idx in range(n - 1, -1, -1):
        ri = r[idx]
        props = fl.props(T, P)
        H = min(design.h_throat * (ri / rt) ** design.h_growth, design.h_throat * design.h_max_factor)
        circ = 2 * np.pi * (ri + design.wall + 0.5 * H)
        n_loc = design.n_channels
        if design.bifurcate:
            while circ / (2 * n_loc) - design.land >= 0.9 * w_throat and circ / n_loc - design.land > design.w_max_factor * w_throat:
                n_loc *= 2
        n_split = max(n_split, n_loc // design.n_channels)
        w = circ / n_loc - design.land
        wmin = min(wmin, w)
        w = max(w, 2e-4)
        if design.v_hold:
            # full design velocity at the throat, tapering where the heat flux falls (keeps jacket dp sane)
            v_loc = design.v_hold * float(np.clip((rt / ri) ** 0.6, 0.3, 1.0))
            H = float(np.clip(mdot_cool / (n_loc * props["rho"] * v_loc * w), 0.8e-3, 12e-3))
        A_ch = w * H
        Dh = 2 * w * H / (w + H)
        v = mdot_cool / (n_loc * props["rho"] * A_ch)
        Re = props["rho"] * v * Dh / props["mu"]
        Nu0 = _NU[coolant][0] * Re**0.8 * props["Pr"] ** 0.4
        # centrifugal secondary-flow enhancement in the curved throat region (Taylor/Niino)
        curv = 1.0 + 0.3 * np.exp(-(((x[idx] - x[it]) / (1.5 * rt)) ** 2))
        eta_film = film_effectiveness(design.film_fraction, ar[idx], idx > it)
        taw = Taw[idx] - eta_film * (Taw[idx] - 700.0)
        Tw_g = Twg_guess
        Tw_c = T + 50
        for _ in range(40):
            sigma = 1.0 / ((0.5 * Tw_g / Tc * fac[idx] + 0.5) ** 0.68 * fac[idx] ** 0.12)
            h_g = BARTZ_CALIBRATION * hg_factor * (chamber_hg_factor if ar[idx] > 1.0 and idx < it else 1.0) * bartz_hg(dt, pc, cstar, mu_g, cp_g, pr_g, ar[idx], rc_throat, sigma)
            corr = (T / max(Tw_c, T)) ** _NU[coolant][1]
            h_c = Nu0 * corr * curv * props["k"] / Dh
            m_fin = np.sqrt(2 * h_c / (k_w * design.land))
            eta_f = np.tanh(m_fin * H) / (m_fin * H)
            h_c_eff = h_c * (w + 2 * eta_f * H) / (w + design.land)
            qi = (taw - T) / (1 / h_g + design.wall / k_w + 1 / h_c_eff)
            new_wg = taw - qi / h_g
            Tw_c = T + qi / h_c_eff
            if abs(new_wg - Tw_g) < 0.05:
                Tw_g = new_wg
                break
            Tw_g = 0.5 * (Tw_g + new_wg)
        Twg_guess = Tw_g
        q[idx], hg[idx], Twg[idx], Twc[idx], Tb[idx], Pc[idx], vel[idx] = qi, h_g, Tw_g, Tw_c, T, P, v
        if idx > 0:
            ds = np.hypot(x[idx] - x[idx - 1], r[idx] - r[idx - 1])
            dA = 2 * np.pi * 0.5 * (r[idx] + r[idx - 1]) * ds
            dQ = qi * dA
            Q += dQ
            h += dQ / mdot_cool
            f = (-1.8 * np.log10((design.roughness / Dh / 3.7) ** 1.11 + 6.9 / Re)) ** -2
            P -= f * ds / Dh * 0.5 * props["rho"] * v**2
            if P < 0.35 * p_in:
                collapsed = True
                P = 0.35 * p_in
            T = fl.T_from_h(h, P)
    notes = []
    if collapsed:
        notes.append("coolant pressure drop exceeds 65% of inlet pressure - enlarge channels")
    if wmin < 0.5e-3:
        notes.append(f"channel width {wmin*1e3:.2f} mm at chamber/throat below AM minimum 0.5 mm - reduce channel count")
    T_dec = fl.spec.T_decomp
    dec_margin = T_dec - Twc.max()
    if dec_margin < 0:
        notes.append(f"coolant-side wall {Twc.max():.0f} K exceeds {fl.spec.name} coking/decomposition limit {T_dec:.0f} K")
    if Twg.max() > mat.T_max:
        notes.append(f"hot-wall {Twg.max():.0f} K exceeds {mat.name} limit {mat.T_max:.0f} K")
    return CoolingResult(x, r, q, hg, Twg, Twc, Tb, Pc, vel, Q, T - T_in, p_in - P, T, h, h_in, float(Twg.max()),
                         float(q.max()), mat.T_max, float(wmin), float(dec_margin), notes)

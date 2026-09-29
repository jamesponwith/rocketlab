"""Pre-computed thermochemical performance maps for fast design optimisation.

For each propellant pair a grid over (O/F, ln Pc) is solved with the full
equilibrium code; along each node the shifting/frozen isentropes are marched
and resampled on a ln(eps) grid.  Queries are answered by cubic/linear
interpolation in microseconds, so optimisers can evaluate 1e5+ designs.
Maps are cached on disk (``~/.cache/rocketlab``).
"""
from __future__ import annotations

import hashlib
import multiprocessing as mp
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator, RegularGridInterpolator

from . import propellants as pr
from .performance import G0, RocketProblem

MAP_VERSION = 3
CACHE_DIR = Path(os.environ.get("ROCKETLAB_CACHE", Path.home() / ".cache" / "rocketlab"))
EPS_SPEC = (1.5, 400.0, 36)
PC_SPEC = (3e5, 600e5, 12)
EPS_GRID = np.exp(np.linspace(np.log(EPS_SPEC[0]), np.log(EPS_SPEC[1]), EPS_SPEC[2]))
PC_GRID = np.exp(np.linspace(np.log(PC_SPEC[0]), np.log(PC_SPEC[1]), PC_SPEC[2]))
# scalar chamber/throat properties stored per node
SCALARS = ("Tc", "Mc", "gc", "cpc", "cstar", "Tt", "gt", "cpt", "Mt", "cstar_fr", "gt_fr", "cpt_fr")


def of_grid(ox, fuel, n=22):
    st = pr.stoichiometric_of(pr.get(ox), pr.get(fuel))
    lo = 0.22 * st if fuel in ("LH2", "GH2") else 0.4 * st
    return np.linspace(lo, 1.25 * st, n)


def _node(args):
    ox, fuel, of, pc = args
    out = {k: np.nan for k in SCALARS}
    curves = {}
    try:
        rp = RocketProblem(ox, fuel, of, pc)
    except Exception:
        return out, None
    ch = rp.chamber
    out.update(Tc=ch.T, Mc=ch.M, gc=ch.gamma_s, cpc=ch.cp_eq)
    for flow in ("shifting", "frozen"):
        try:
            th = rp.throat(flow)
        except Exception:
            return out, None
        u_t = np.sqrt(2 * (rp.h0 - th.h))
        flux_t = th.rho * u_t
        if flow == "shifting":
            out.update(cstar=pc / flux_t, Tt=th.T, gt=th.gamma_s, cpt=th.cp_eq, Mt=th.M)
        else:
            out.update(cstar_fr=pc / flux_t, gt_fr=th.gamma_fr, cpt_fr=th.cp_fr)
        eps_l, isp_l, pe_l, te_l = [1.0], [(u_t + th.P / (th.rho * u_t)) / G0], [th.P], [th.T]
        guess = th
        for lnr in np.linspace(np.log(th.P) - 0.05, np.log(th.P) - 17.0, 160):
            P = np.exp(lnr)
            try:
                st = rp.expand(P, flow, guess=guess)
            except Exception:
                break
            guess = st
            u = np.sqrt(max(2 * (rp.h0 - st.h), 1e-9))
            e = flux_t / (st.rho * u)
            eps_l.append(e); isp_l.append((u + P / (st.rho * u)) / G0); pe_l.append(P); te_l.append(st.T)
            if e > EPS_GRID[-1] * 1.05:
                break
        le = np.log(eps_l)
        order = np.argsort(le)
        le = le[order]
        keep = np.concatenate([[True], np.diff(le) > 1e-9])
        le = le[keep]
        f = lambda arr: PchipInterpolator(le, np.asarray(arr)[order][keep], extrapolate=True)(np.log(EPS_GRID))
        curves[flow] = np.stack([f(isp_l), np.log(f(pe_l)) if False else f(np.log(pe_l)), f(te_l)])
    return out, curves


@dataclass
class MapPoint:
    isp_vac: float
    isp_vac_frozen: float
    cstar: float
    cstar_frozen: float
    pe: float
    Te: float
    Tc: float
    Mc: float
    gamma_c: float
    cp_c: float
    Tt: float
    gamma_t: float
    cp_t: float
    Mt: float


class PerformanceMap:
    def __init__(self, ox, fuel, of_pts=22, workers=None, verbose=False):
        self.ox, self.fuel = ox, fuel
        self.of = of_grid(ox, fuel, of_pts)
        self.lnpc = np.log(PC_GRID)
        self.lneps = np.log(EPS_GRID)
        # key on the grid *definition*: computed floats differ in the last ulp across platforms (WebAssembly vs glibc)
        key = hashlib.md5(f"{MAP_VERSION}|{ox}|{fuel}|{of_pts}|{PC_SPEC}|{EPS_SPEC}".encode()).hexdigest()[:12]
        path = CACHE_DIR / f"perfmap_{ox}_{fuel}_{key}.npz"
        if path.exists():
            d = np.load(path)
            self.scal, self.curv = d["scal"], d["curv"]
        else:
            self._build(workers, verbose)
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, scal=self.scal, curv=self.curv)
        self._interp()

    def _build(self, workers, verbose):
        jobs = [(self.ox, self.fuel, float(o), float(p)) for o in self.of for p in PC_GRID]
        if verbose:
            print(f"[perfmap] building {self.ox}/{self.fuel}: {len(jobs)} equilibrium nodes ...", flush=True)
        if sys.platform == "emscripten" or workers == 1:   # no processes in the browser
            res = [_node(j) for j in jobs]
        else:
            ctx = mp.get_context("fork") if sys.platform.startswith("linux") else None
            with ProcessPoolExecutor(max_workers=workers or min(os.cpu_count() or 2, 16), mp_context=ctx) as ex:
                res = list(ex.map(_node, jobs, chunksize=4))
        no, npc, ne = len(self.of), len(PC_GRID), len(EPS_GRID)
        self.scal = np.full((len(SCALARS), no, npc), np.nan)
        self.curv = np.full((2, 3, no, npc, ne), np.nan)
        for idx, (sc, cv) in enumerate(res):
            i, j = divmod(idx, npc)
            self.scal[:, i, j] = [sc[k] for k in SCALARS]
            if cv is not None:
                self.curv[0, :, i, j] = cv["shifting"]
                self.curv[1, :, i, j] = cv["frozen"]
        # fill any failed nodes from neighbours along O/F
        for arr, ax in ((self.scal, (1, 2)), (self.curv, (2, 3))):
            view = np.moveaxis(arr, ax, (0, 1))  # (no, npc, ...) view into arr
            bad = np.isnan(view.reshape(no, npc, -1)).any(axis=2)
            for i, j in zip(*np.nonzero(bad)):
                nb = [k for k in range(no) if not bad[k, j]]
                if nb:
                    view[i, j] = view[min(nb, key=lambda k: abs(k - i)), j]

    def _interp(self):
        self._s = RegularGridInterpolator((self.of, self.lnpc), np.moveaxis(self.scal, 0, -1), method="cubic",
                                          bounds_error=False, fill_value=None)
        curv = self.curv.reshape(6, *self.curv.shape[2:])       # (flow*qty, of, pc, eps)
        self._c = RegularGridInterpolator((self.of, self.lnpc, self.lneps), np.moveaxis(curv, 0, -1),
                                          method="linear", bounds_error=False, fill_value=None)

    @property
    def of_range(self):
        return float(self.of[0]), float(self.of[-1])

    def __call__(self, of, pc, eps) -> MapPoint:
        sv = self._s([[of, np.log(pc)]])[0]
        s = dict(zip(SCALARS, sv))
        c = self._c([[of, np.log(pc), np.log(eps)]])[0]  # shifting: isp,lnpe,Te ; frozen: isp,lnpe,Te
        return MapPoint(isp_vac=c[0], isp_vac_frozen=c[3], cstar=s["cstar"], cstar_frozen=s["cstar_fr"],
                        pe=float(np.exp(c[1])), Te=c[2], Tc=s["Tc"], Mc=s["Mc"], gamma_c=s["gc"], cp_c=s["cpc"],
                        Tt=s["Tt"], gamma_t=s["gt"], cp_t=s["cpt"], Mt=s["Mt"])


_MAPS: dict = {}


def get_map(ox, fuel, verbose=True) -> PerformanceMap:
    k = (ox, fuel)
    if k not in _MAPS:
        _MAPS[k] = PerformanceMap(ox, fuel, verbose=verbose)
    return _MAPS[k]

"""Thermodynamic species database (NASA 7-coefficient polynomials).

Coefficients are the GRI-Mech 3.0 / NASA Burcat fits, valid 200-3500 K with
graceful extrapolation to ~4500 K (sufficient for LOX/hydrocarbon chambers).
All quantities are molar and non-dimensional (cp/R, h/RT, s/R).
"""
from __future__ import annotations

import numpy as np

R_UNIV = 8.314462618  # J/(mol K)
P_REF = 101325.0      # Pa, reference pressure of the GRI data set
T_MID = 1000.0

ATOMIC_MASS = {"H": 1.00794e-3, "O": 15.9994e-3, "C": 12.0107e-3, "N": 14.0067e-3}  # kg/mol
ELEMENTS = ("H", "O", "C", "N")

# name: (elements, low-T coeffs [200-1000 K], high-T coeffs [1000-3500 K])
_DATA = {
    "H2": ({"H": 2},
           [2.34433112e+00, 7.98052075e-03, -1.94781510e-05, 2.01572094e-08, -7.37611761e-12, -9.17935173e+02, 6.83010238e-01],
           [3.33727920e+00, -4.94024731e-05, 4.99456778e-07, -1.79566394e-10, 2.00255376e-14, -9.50158922e+02, -3.20502331e+00]),
    "O2": ({"O": 2},
           [3.78245636e+00, -2.99673416e-03, 9.84730201e-06, -9.68129509e-09, 3.24372837e-12, -1.06394356e+03, 3.65767573e+00],
           [3.28253784e+00, 1.48308754e-03, -7.57966669e-07, 2.09470555e-10, -2.16717794e-14, -1.08845772e+03, 5.45323129e+00]),
    "H": ({"H": 1},
          [2.50000000e+00, 7.05332819e-13, -1.99591964e-15, 2.30081632e-18, -9.27732332e-22, 2.54736599e+04, -4.46682853e-01],
          [2.50000001e+00, -2.30842973e-11, 1.61561948e-14, -4.73515235e-18, 4.98197357e-22, 2.54736599e+04, -4.46682914e-01]),
    "O": ({"O": 1},
          [3.16826710e+00, -3.27931884e-03, 6.64306396e-06, -6.12806624e-09, 2.11265971e-12, 2.91222592e+04, 2.05193346e+00],
          [2.56942078e+00, -8.59741137e-05, 4.19484589e-08, -1.00177799e-11, 1.22833691e-15, 2.92175791e+04, 4.78433864e+00]),
    "OH": ({"O": 1, "H": 1},
           [3.99201543e+00, -2.40131752e-03, 4.61793841e-06, -3.88113333e-09, 1.36411470e-12, 3.61508056e+03, -1.03925458e-01],
           [3.09288767e+00, 5.48429716e-04, 1.26505228e-07, -8.79461556e-11, 1.17412376e-14, 3.85865700e+03, 4.47669610e+00]),
    "H2O": ({"H": 2, "O": 1},
            [4.19864056e+00, -2.03643410e-03, 6.52040211e-06, -5.48797062e-09, 1.77197817e-12, -3.02937267e+04, -8.49032208e-01],
            [3.03399249e+00, 2.17691804e-03, -1.64072518e-07, -9.70419870e-11, 1.68200992e-14, -3.00042971e+04, 4.96677010e+00]),
    "HO2": ({"H": 1, "O": 2},
            [4.30179801e+00, -4.74912051e-03, 2.11582891e-05, -2.42763894e-08, 9.29225124e-12, 2.94808040e+02, 3.71666245e+00],
            [4.01721090e+00, 2.23982013e-03, -6.33658150e-07, 1.14246370e-10, -1.07908535e-14, 1.11856713e+02, 3.78510215e+00]),
    "CO": ({"C": 1, "O": 1},
           [3.57953347e+00, -6.10353680e-04, 1.01681433e-06, 9.07005884e-10, -9.04424499e-13, -1.43440860e+04, 3.50840928e+00],
           [2.71518561e+00, 2.06252743e-03, -9.98825771e-07, 2.30053008e-10, -2.03647716e-14, -1.41518724e+04, 7.81868772e+00]),
    "CO2": ({"C": 1, "O": 2},
            [2.35677352e+00, 8.98459677e-03, -7.12356269e-06, 2.45919022e-09, -1.43699548e-13, -4.83719697e+04, 9.90105222e+00],
            [3.85746029e+00, 4.41437026e-03, -2.21481404e-06, 5.23490188e-10, -4.72084164e-14, -4.87591660e+04, 2.27163806e+00]),
    "CH4": ({"C": 1, "H": 4},
            [5.14987613e+00, -1.36709788e-02, 4.91800599e-05, -4.84743026e-08, 1.66693956e-11, -1.02466476e+04, -4.64130376e+00],
            [7.48514950e-02, 1.33909467e-02, -5.73285809e-06, 1.22292535e-09, -1.01815230e-13, -9.46834459e+03, 1.84373180e+01]),
    "N2": ({"N": 2},
           [3.298677e+00, 1.4082404e-03, -3.963222e-06, 5.641515e-09, -2.444854e-12, -1.0208999e+03, 3.950372e+00],
           [2.92664e+00, 1.4879768e-03, -5.68476e-07, 1.009704e-10, -6.753351e-15, -9.227977e+02, 5.980528e+00]),
    "N": ({"N": 1},
          [2.5, 0.0, 0.0, 0.0, 0.0, 5.6104637e+04, 4.1939087e+00],
          [2.4159429e+00, 1.7489065e-04, -1.1902369e-07, 3.0226245e-11, -2.0360982e-15, 5.6133773e+04, 4.6496096e+00]),
    "NO": ({"N": 1, "O": 1},
           [4.2184763e+00, -4.638976e-03, 1.1041022e-05, -9.3361354e-09, 2.803577e-12, 9.844623e+03, 2.2808464e+00],
           [3.2606056e+00, 1.1911043e-03, -4.2917048e-07, 6.9457669e-11, -4.0336099e-15, 9.9209746e+03, 6.3693027e+00]),
    "NH3": ({"N": 1, "H": 3},
            [4.2860274e+00, -4.660523e-03, 2.1718513e-05, -2.2808887e-08, 8.2638046e-12, -6.7417285e+03, -6.2537277e-01],
            [2.6344521e+00, 5.666256e-03, -1.7278676e-06, 2.3867161e-10, -1.2578786e-14, -6.5446958e+03, 6.5662928e+00]),
}

# Condensed species (pure phases; no mixing entropy)
_CONDENSED = {
    "C(gr)": ({"C": 1},
              [-3.10872072e-01, 4.40353686e-03, 1.90394118e-06, -6.38546966e-09, 2.98964248e-12, -1.08650794e+02, 1.11382953e+00],
              [1.45571829e+00, 1.71702216e-03, -6.97562786e-07, 1.35277032e-10, -9.67590652e-15, -6.95138814e+02, -8.52583033e+00]),
}
_ALL = {**_DATA, **_CONDENSED}


class SpeciesSet:
    """Vectorised thermodynamic evaluation for a set of gaseous species."""

    def __init__(self, names):
        self.names = list(names)
        self.index = {n: i for i, n in enumerate(self.names)}
        self.low = np.array([_ALL[n][1] for n in self.names]).reshape(-1, 7)
        self.high = np.array([_ALL[n][2] for n in self.names]).reshape(-1, 7)
        present = [e for e in ELEMENTS if any(e in _ALL[n][0] for n in self.names)]
        self.elements = present
        self.A = np.array([[_ALL[n][0].get(e, 0) for n in self.names] for e in present], dtype=float)
        self.mw = np.array([sum(c * ATOMIC_MASS[e] for e, c in _ALL[n][0].items()) for n in self.names])

    def matrix_for(self, elements):
        return np.array([[_ALL[n][0].get(e, 0) for n in self.names] for e in elements], dtype=float).reshape(
            len(elements), len(self.names))

    @classmethod
    def for_elements(cls, elements):
        el = set(elements)
        return cls([n for n, d in _DATA.items() if set(d[0]).issubset(el)])

    @classmethod
    def condensed_for_elements(cls, elements):
        el = set(elements)
        return cls([n for n, d in _CONDENSED.items() if set(d[0]).issubset(el)])

    def _coeffs(self, T):
        return self.high if T >= T_MID else self.low

    def cp_R(self, T):
        a = self._coeffs(T)
        return a[:, 0] + T * (a[:, 1] + T * (a[:, 2] + T * (a[:, 3] + T * a[:, 4])))

    def h_RT(self, T):
        a = self._coeffs(T)
        return (a[:, 0] + T * (a[:, 1] / 2 + T * (a[:, 2] / 3 + T * (a[:, 3] / 4 + T * a[:, 4] / 5)))
                + a[:, 5] / T)

    def s_R(self, T):
        a = self._coeffs(T)
        return (a[:, 0] * np.log(T) + T * (a[:, 1] + T * (a[:, 2] / 2 + T * (a[:, 3] / 3 + T * a[:, 4] / 4)))
                + a[:, 6])


def species_elements(name):
    return dict(_DATA[name][0])


def species_mw(name):
    return sum(c * ATOMIC_MASS[e] for e, c in _DATA[name][0].items())


def ideal_gas_h(name, T):
    """Molar enthalpy [J/mol] of a single ideal-gas species (standard formation basis)."""
    s = SpeciesSet([name])
    return float(s.h_RT(T)[0] * R_UNIV * T)


def ideal_gas_cp(name, T):
    s = SpeciesSet([name])
    return float(s.cp_R(max(T, 200.0))[0] * R_UNIV)

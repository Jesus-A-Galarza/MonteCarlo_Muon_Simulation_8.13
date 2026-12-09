"""Sea-level differential intensity per normal area, sr, second, and GeV of kinetic energy."""
from functools import lru_cache
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import RegularGridInterpolator

MUON_GEV = 0.1056583755
T_MIN, T_MAX = 0.01, 1.0e4


def differential(kinetic_gev, cosine, soft_scale=1.0):
    """Guan et al. (2015) eqs. 2-3. soft_scale changes only T < 0.5 GeV."""
    t, c = np.broadcast_arrays(kinetic_gev, cosine)
    p1, p2, p3, p4, p5 = 0.102573, -0.068287, 0.958633, 0.0407253, 0.817285
    cstar = np.sqrt((c*c + p1*p1 + p2*c**p3 + p4*c**p5) / (1 + p1*p1 + p2 + p4))
    energy = t + MUON_GEV
    pion_kaon = 1/(1 + 1.1*energy*cstar/115) + 0.054/(1 + 1.1*energy*cstar/850)
    soft = 1 + (soft_scale - 1)*np.maximum(0, 1 - t/0.5)
    return 0.14*(energy + 3.64/cstar**1.29)**(-2.7)*pion_kaon*soft


@lru_cache(maxsize=10)
def integral_grid(soft_scale):
    if not np.isfinite(soft_scale) or soft_scale < 0:
        raise ValueError("soft_scale must be finite and nonnegative")
    t = np.geomspace(T_MIN, T_MAX, 1201)
    c = np.linspace(0, 1, 161)
    j = differential(t[None, :], c[:, None], soft_scale)
    above = -cumulative_trapezoid(j[:, ::-1], t[::-1], axis=1, initial=0)[:, ::-1]
    return RegularGridInterpolator((c, np.log(t)), above)


def intensity_above(kinetic_gev, cosine, soft_scale=1.0):
    t, c = np.broadcast_arrays(kinetic_gev, cosine)
    return integral_grid(float(soft_scale))((c, np.log(np.clip(t, T_MIN, T_MAX))))

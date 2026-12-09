"""CSDA range in g/cm² and kinetic energy in MeV. PDG tables bundled offline."""
from functools import lru_cache
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parent


class RangeTable:
    def __init__(self, rows):
        rows = np.asarray(rows, dtype=float)
        if (rows.ndim != 2 or rows.shape[1] != 3 or len(rows) < 2 or
                not np.all(np.isfinite(rows)) or np.any(rows <= 0) or
                np.any(np.diff(rows[:, [0, 2]], axis=0) <= 0)):
            raise ValueError("Range rows must be positive [T_MeV, stopping, range], increasing in T and range")
        self.t, self.stop, self.r = rows.T
        self.lt, self.lr = np.log(self.t), np.log(self.r)

    @staticmethod
    def _interp(x, xp, yp):
        x = np.asarray(x)
        safe = np.maximum(x, 1e-240)
        lx = np.log(safe)
        result = np.interp(lx, xp, yp)
        for idx, neighbor, mask in [(0, 1, lx < xp[0]), (-1, -2, lx > xp[-1])]:
            slope = (yp[idx] - yp[neighbor])/(xp[idx] - xp[neighbor])
            result = np.where(mask, yp[idx] + slope*(lx - xp[idx]), result)
        return np.where(x <= 0, 0, np.exp(np.clip(result, -740, 700)))

    def range(self, kinetic_mev):
        return self._interp(kinetic_mev, self.lt, self.lr)

    def energy(self, mass_depth):
        return self._interp(mass_depth, self.lr, self.lt)

    def before(self, outgoing_mev, mass_depth):
        return self.energy(self.range(outgoing_mev) + mass_depth)

    def after(self, incoming_mev, mass_depth):
        return self.energy(np.maximum(0, self.range(incoming_mev) - mass_depth))


@lru_cache(maxsize=64)
def bundled(name):
    if not isinstance(name, str) or name not in {p.stem for p in (ROOT/'tables').glob('*.csv')}:
        raise ValueError(f"Unknown range table {name}. Supply range_rows for a new substance.")
    return RangeTable(np.loadtxt(ROOT/'tables'/f'{name}.csv', delimiter=',', skiprows=1))


def properties(config):
    db = json.loads((ROOT/'materials.json').read_text())
    for name, edits in config.get('materials', {}).items():
        db[name] = dict(db.get(name, {}), **edits)
    result = {}
    for name, m in db.items():
        rho = float(m['density_g_cm3'])
        if not np.isfinite(rho) or rho <= 0:
            raise ValueError(f"Invalid density for {name}")
        curve = RangeTable(m['range_rows']) if 'range_rows' in m else bundled(m['table'])
        result[name] = (rho, curve)
    return result

import json
from copy import deepcopy
from pathlib import Path
import numpy as np
from .materials import properties


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def numbers(value, n, positive=False):
    a = np.asarray(value, dtype=float)
    return a.shape == (n,) and np.all(np.isfinite(a)) and (not positive or np.all(a > 0))


def validate(cfg, mats=None):
    mats = properties(cfg) if mats is None else mats
    if cfg['version'] != 1 or not cfg['positions']:
        raise ValueError("Use schema version 1 and at least one position.")
    ids = set()
    for b in cfg['solids']:
        if not b['id'] or b['id'] in ids or not numbers(b['center_m'], 3) or not numbers(b['size_m'], 3, True):
            raise ValueError("Each solid needs a unique ID, finite center and positive dimensions.")
        if b['material'] not in {*mats, 'void'} or not numbers(b.get('rotation_deg', [0,0,0]), 3):
            raise ValueError(f"Invalid material or rotations in {b['id']}")
        ids.add(b['id'])
    for name, p in cfg['positions'].items():
        d = {**cfg['detector'], **p.get('detector', {})}
        orientation = d.get('orientation')
        tilt = d.get('tilt_deg', 0)
        azimuth = d.get('azimuth_deg', 0)
        if (orientation not in {'vertical', 'tilted'} or not numbers(p['xyz_m'], 3)
                or not numbers([tilt, azimuth], 2) or not 0 <= tilt <= 90
                or (orientation == 'vertical' and tilt != 0)):
            raise ValueError(f"Set finite coordinates and a valid vertical or tilted orientation for {name}")
        if not numbers(d['face_cm'], 2, True) or not numbers([d['thickness_cm'], d['separation_cm'], p['hours']], 3, True) or d['separation_cm'] < d['thickness_cm']:
            raise ValueError("Invalid active dimensions, center separation or exposure.")
        if not numbers(d['efficiency'], 2) or not 0 <= min(d['efficiency']) <= max(d['efficiency']) <= 1:
            raise ValueError("Each efficiency must be in [0,1].")
        if not numbers(d.get('offset_cm', [0, 0]), 2) or not numbers([d['threshold_mev']], 1) or d['threshold_mev'] < 0:
            raise ValueError("Invalid offset or threshold.")
    return cfg


def resolve(cfg, path):
    """JSON Pointer, with named solids accessed by their list index."""
    if not path.startswith('/'):
        raise ValueError("Parameter paths must begin with /")
    node = cfg
    fields = path[1:].split('/')
    for key in fields[:-1]:
        node = node[int(key)] if isinstance(node, list) else node[key]
    return node, int(fields[-1]) if isinstance(node, list) else fields[-1]


def draw_configuration(cfg, rng):
    c = deepcopy(cfg)
    for p in c.get('uncertainties', []):
        lo, hi = p['uniform']
        if not np.isfinite([lo, hi]).all() or hi < lo:
            raise ValueError("Invalid uncertainty interval")
        value = rng.uniform(lo, hi)
        for path in p['paths']:
            node, key = resolve(c, path)
            node[key] = value
    return c

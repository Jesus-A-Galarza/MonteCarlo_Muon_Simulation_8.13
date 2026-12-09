"""Compare two geometry calculations for the spacing sensitivity example."""
from pathlib import Path
import json
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq
import numpy as np
from simulate_field import finite_response, uniform_slab
from cw.engine import trace

base = Path(__file__).resolve().parent
gaps = np.linspace(2.85, 3.8, 20)
midplane_rate = []
volume_rate = []
for gap in gaps:
    model = uniform_slab(38, gap)
    _, shield, *_ = trace(model, 'reference', 131072, 4271)
    midplane_rate.append(float(shield.mean()))
    volume_rate.append(float(np.mean([
        finite_response(gap, 0., 38, exponent=16, seed=813+i) for i in range(4)
    ])))

fits = {}
rates = (midplane_rate, volume_rate)
names = ('midplane', 'finite_volume')
output = {'spacing_cm': gaps.tolist()}
checks = json.loads((base/'run_checks.json').read_text())
for name, r in zip(names, rates):
    curve = PchipInterpolator(gaps, r)
    baseline = float(curve(3.0))
    targets = {}
    for comparison in ('Hayden / Baker','Junior Lab / Baker'):
        ratio = checks['ratios'][comparison]['pressure_temperature']['ratio']
        targets[comparison] = brentq(lambda d: curve(d) / baseline - ratio, 3, 3.8)
    output[name] = {'ratios': (np.asarray(r)/baseline).tolist(), 'target_spacing_cm': targets}
    print(name, targets)

(base/'spacing_curve.json').write_text(json.dumps(output,indent=2) + '\n')

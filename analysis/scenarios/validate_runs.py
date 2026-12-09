"""Field checks using only the five existing CosmicWatch runs."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import binomtest, chi2
from cw.analysis import ratio_interval
from cw.engine import trace

BASE = Path(__file__).resolve().parent
ROOF_FIT = BASE.parent / 'cw_roof_fit'
RATE_MODELS = {'raw': 'live_s', 'pressure': 'exposure_pressure_s',
               'pressure_temperature': 'exposure_primary_s'}

def contrast(a, b, exposure, cut=0, null=1.):
    key = f'coinc_ge_{cut}_mv'
    na, nb = int(a[key].sum()), int(b[key].sum())
    ea, eb = float(a[exposure].sum()), float(b[exposure].sum())
    ra, rb = na / ea, nb / eb
    return dict(ratio=ra/rb, ci95=ratio_interval(na, ea, nb, eb), counts=[na, nb],
                exposure_s=[ea, eb], rate_hz=[ra, rb],
                p_count_only=binomtest(na, na+nb, null*ea/(null*ea+eb)).pvalue)

def clock_matched(a, b, exposure):
    count = 'coinc_ge_0_mv'
    x, y = [frame.groupby('local_hour')[[count, exposure]].sum()
            for frame in (a, b)]
    hours = x.index.intersection(y.index)
    na, ea = x.loc[hours].to_numpy().T
    nb, eb = y.loc[hours].to_numpy().T
    total = na + nb
    offset = np.log(ea/eb)

    def log_likelihood(log_ratio):
        arg = log_ratio + offset
        return float(na @ arg - total @ np.logaddexp(0., arg))

    def derivative(log_ratio):
        return float(np.sum(na - total/(1 + np.exp(-log_ratio-offset))))

    est = brentq(derivative, -1., 1.)
    loss95 = chi2.ppf(.95, 1) / 2

    def boundary(log_ratio):
        return log_likelihood(est) - log_likelihood(log_ratio) - loss95

    ci = np.exp([brentq(boundary, -2., est), brentq(boundary, est, 2.)])
    return dict(ratio=float(np.exp(est)), ci95=ci.tolist(), hour_strata=len(hours),
                counts=[int(sum(na)), int(sum(nb))])

def find_gap(target_ratios):
    config = json.loads((ROOF_FIT / 'fitted_configs/baker.json').read_text())
    detector = config['detector']
    n, seed = 262144, 4271
    drift = {}
    for cm in [15., 38.]:
        roof = next(piece for piece in config['solids'] if piece['id']=='roof')
        old_thickness = roof['size_m'][2]
        new_thickness = cm/100
        roof['center_m'][2] += (new_thickness-old_thickness)/2
        roof['size_m'][2] = new_thickness

        def rate(gap_cm):
            detector['separation_cm'] = float(gap_cm)
            _, shield, *_ = trace(config, 'upper', n, seed)
            return float(shield.mean())

        baseline = rate(3.)
        drift[str(cm)] = dict(baseline_rate_hz=baseline)
        for name, ratio in target_ratios.items():
            root = brentq(lambda gap: rate(gap) / baseline - ratio, 3., 5., xtol=.0002)
            drift[str(cm)][name] = dict(gap_cm=root, added_mm=(root - 3)*10)
    return drift

def main():
    frame = pd.read_csv(ROOF_FIT / 'results/five_minute_environment.csv')
    frame['local_hour'] = pd.to_datetime(frame.utc_midpoint, format='ISO8601', utc=True).dt.tz_convert(
        'America/New_York').dt.hour
    by_run = {key:g.reset_index(drop=True) for key, g in frame.groupby('run')}
    b10, h11, b12, j13, b17 = [by_run[k] for k in ('B10', 'H11', 'B12', 'J13', 'B17')]
    baker = pd.concat([b10,b17])
    pairs = {'Hayden / Baker': (h11,baker), 'Junior Lab / Baker': (j13,baker),
             'Baker tilt / vertical':(b12,baker), 'Baker repeat': (b17,b10),
             'Hayden / first Baker': (h11,b10),
             'Junior Lab / Hayden': (j13,h11)}
    ratios = {name: {kind: contrast(a,b,expo) for kind,expo in RATE_MODELS.items()}
              for name,(a,b) in pairs.items()}
    exposure = RATE_MODELS['pressure_temperature']
    clock = {name: clock_matched(a,b,exposure) for name,(a,b) in pairs.items()}
    # B10 ended in a partial 5-minute bin. Use that bin and the preceding
    # complete bins while keeping both windows within 5 min of the chosen duration.
    crossover = {}
    for hours in (2, 4, 8):
        a = h11[h11.elapsed_start_s < 3600*hours]
        b = b10.tail(12*hours+1)
        crossover[str(hours)] = {kind: contrast(a,b,expo) for kind,expo in RATE_MODELS.items()}
        crossover[str(hours)]['pressure_hpa'] = [
            float(np.average(g.pressure_kbos_hpa, weights=g.live_s)) for g in (a,b)]
    cuts = {name: {str(cut):contrast(a,b,exposure,cut) for cut in (0,10,15,20,25,30,35,40,50,60)}
            for name,(a,b) in pairs.items()}
    tilt = contrast(b12, baker, exposure, null=.851)
    drift = find_gap({name:ratios[name]['pressure_temperature']['ratio'] for name in
                      ('Hayden / Baker','Junior Lab / Baker')})
    answer = dict(ratios=ratios, clock_matched=clock, near_switch=crossover, cuts=cuts,
                  tilt_counting_test_against_0_851=tilt, vertical_separation_sensitivity=drift)
    (BASE/'run_checks.json').write_text(json.dumps(answer,indent=2) + '\n')

    for name, item in ratios.items():
        q = item['pressure_temperature']
        print(name, round(q['ratio'],5), [round(i,5) for i in q['ci95']],
              'clock matched:', clock[name])
    for hours, item in crossover.items():
        print(f'{hours} h around the move:', item['pressure_temperature'],
              'ambient pressure:', item['pressure_hpa'])
    for name, values in cuts.items():
        print(name, 'cut results:', [(cut, round(values[cut]['ratio'],3),
              np.round(values[cut]['ci95'],3).tolist()) for cut in ('0','20','40')])
    print('Tilt-counting test:', tilt['p_count_only'])
    print('Sensitivity to gap:', drift)

if __name__ == '__main__':
    main()

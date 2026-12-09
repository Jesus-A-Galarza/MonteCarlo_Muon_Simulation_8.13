"""Native SD event schema. Each file is one chronological device stream."""
from pathlib import Path
import re
import numpy as np
from scipy.stats import beta, chi2, binomtest
from scipy.special import xlogy
from scipy.optimize import brentq


def events(path):
    with Path(path).open(encoding='utf-8-sig') as f:
        hdr = None
        rows = []
        for line, raw in enumerate(f, 1):
            text = raw.strip()
            if not text:
                continue
            if text.startswith('#'):
                names = text.lstrip('# ').split()
                if names and names[0].lower() == 'event':
                    if hdr is not None and names != hdr:
                        raise ValueError(f"Schema change at line {line}")
                    hdr = names
                continue
            if hdr is None:
                raise ValueError("Missing commented v3 event header")
            fields = raw.strip().split('\t')
            if len(fields) < len(hdr):
                raise ValueError(f"Incomplete event at line {line}")
            rows.append(dict(zip(hdr, (x.strip() for x in fields))))
    if not rows:
        raise ValueError("Empty run")
    def key(x):
        return re.sub(r'[^a-z0-9]', '', x.lower())
    mapping = {key(h):h for h in hdr}
    result = {}
    for k in ['event','timestampms','deadtimeus','coincident','sipmmv','tempc','pressurepa','adc1','adc2','time','date','id']:
        if k in mapping:
            vals = [r[mapping[k]] for r in rows]
            result[k] = np.array(vals) if k in ('time','date','id') else np.array(vals, dtype=float)
    required = {'event','timestampms','deadtimeus','coincident'}
    if not required <= result.keys():
        raise ValueError(f"Missing v3 fields: {sorted(required-result.keys())}")
    nums = result['event']
    if (not all(np.isfinite(v).all() for k,v in result.items() if v.dtype.kind=='f')
        or np.any(nums != np.floor(nums)) or np.any(np.diff(nums) != 1)
        or np.any(np.diff(result['timestampms']) < 0)
        or np.any(result['timestampms'] < 0) or np.any(result['deadtimeus'] < 0)
        or not np.isin(result['coincident'], [0,1]).all()):
        raise ValueError("Invalid, reset or missing records. Split at discontinuities and document gaps.")
    if 'id' in result and len(set(result['id'])) != 1:
        raise ValueError("Use one device per stream; do not pool partner copies.")
    return result


def poisson_ci(n, exposure, conf=.95):
    q=(1-conf)/2
    return [float(chi2.ppf(q,2*n)/2/exposure) if n else 0,
            float(chi2.ppf(1-q,2*(n+1))/2/exposure)]


def summarize(path, min_mv=None, start_ms=None):
    a=events(path)
    tick=a['timestampms']
    if start_ms is None:
        # A continued file is left-truncated. Its first event is an interval boundary.
        at_boot=a['event'][0] == 1
        start=0.0 if at_boot else tick[0]
        first=0 if at_boot else 1
    else:
        start=float(start_ms)
        if start<0 or start>tick[0]:
            raise ValueError("start_ms must be a known preceding boundary")
        first=0
    clock=(tick[-1]-start)/1000
    dead=a['deadtimeus'][first:].sum()/1e6
    live=clock-dead
    if live<=0:
        raise ValueError("Nonpositive exposure")
    mask=a['coincident'][first:].astype(bool)
    if min_mv is not None:
        if 'sipmmv' not in a:
            raise ValueError("A pulse cut needs SiPM[mV]")
        mask &= a['sipmmv'][first:] >= min_mv
    k=int(mask.sum())
    n=int(len(mask))
    summary=dict(file=Path(path).name, device=(str(a['id'][0]) if 'id' in a else None),
                 records_read=len(tick), counted_events=n, coincidences=k,
                 all_flags=int(a['coincident'][first:].sum()), min_mv=min_mv,
                 wall_s=clock, dead_s=float(dead), live_s=float(live), live_fraction=float(live/clock),
                 coinc_wall_hz=k/clock, coinc_live_hz=k/live, coinc_live_se_hz=np.sqrt(k)/live,
                 coinc_live_ci95=poisson_ci(k,live), trigger_live_hz=n/live,
                 trigger_live_se_hz=np.sqrt(n)/live, start_ms=start, last_ms=float(tick[-1]))
    for field in ['tempc','pressurepa','sipmmv']:
        if field in a:
            v=a[field][first:]
            summary[field+'_min_med_max']=[float(np.min(v)),float(np.median(v)),float(np.max(v))]
    return summary


def ratio_interval(n, t, k, u, conf=.95):
    """Exact conditional Poisson-rate-ratio interval, including zero-count boundaries."""
    if t <= 0 or u <= 0 or n+k == 0:
        raise ValueError("Two positive live times and at least one count are required")
    q=(1-conf)/2
    pl=beta.ppf(q,n,k+1) if n else 0
    ph=beta.ppf(1-q,n+1,k) if k else 1
    return [float(pl/(1-pl)*u/t),float(ph/(1-ph)*u/t) if ph<1 else None]


def feasibility(wall_rate, hours):
    """Median Asimov likelihood-ratio significance for two equal-exposure Poisson observations."""
    n=wall_rate*3600*hours
    def z(a):
        b=1-a
        return np.sqrt(2*n*(np.log(2/(1+b))+xlogy(b,2*b/(1+b))))
    return dict(hours=hours, expected=n, rate_rel_se=1/np.sqrt(n),
                ratio_rel_se=np.sqrt(2/n), **{f'atten_{s}sigma':brentq(lambda a:z(a)-s,0,1)
                if z(1)>=s else None for s in [3,5]})


def compare(manifest, directory, n_rays=32768, seed=813):
    """Pool repeat runs at a station; require one nominated reference. Keep one common scale."""
    from .config import load
    from .engine import trace,standard_error
    from pathlib import Path
    root=Path(directory)
    groups={}
    models={}
    pressure=manifest.get('pressure_correction')
    seen=set()
    for item in manifest['runs']:
        name=item['station']
        f=(root/item['file']).resolve()
        if f in seen:
            raise ValueError("The same run was listed twice")
        seen.add(f)
        s=summarize(f, item.get('min_mv',manifest.get('min_mv')), item.get('start_ms'))
        model_path=(root/item['config']).resolve()
        key=(str(model_path),item['position'],s['min_mv'])
        if name not in groups:
            if key[:2] not in models:
                _,v,*_=trace(load(model_path),item['position'],n_rays,seed)
                models[key[:2]]=v
            v=models[key[:2]]
            groups[name]=dict(key=key,n=0,live=0.,wall=0.,effective=0.,model_hz=float(v.mean()),mc_se_hz=standard_error(v))
        g=groups[name]
        if key!=g['key']:
            raise ValueError("Each named station must have one configuration, position and pulse cut")
        g['n']+=s['coincidences']
        g['live']+=s['live_s']
        g['wall']+=s['wall_s']
        factor=1.
        if pressure is not None:
            factor+=pressure['beta_per_hpa']*(item['mean_common_elevation_hpa']-pressure['reference_hpa'])
            if not np.isfinite(factor) or factor<=0:
                raise ValueError("Invalid pressure adjustment")
        g['effective']+=factor*s['live_s']
    refname=manifest['reference']
    ref=groups[refname]
    if len(groups)<2 or ref['n']==0 or min(g['model_hz'] for g in groups.values())<=0:
        raise ValueError("Comparison needs two stations, a nonempty reference and positive model rates")
    if len({g['key'][2] for g in groups.values()})>1:
        raise ValueError("Use the same analysis threshold at all stations")
    scale=ref['n']/(ref['effective']*ref['model_hz'])
    out=[]
    for name,g in groups.items():
        obs=g['n']/g['effective']
        t=g['model_hz']/ref['model_hz']
        pred=scale*g['model_hz']
        row=dict(station=name,counts=g['n'],live_s=g['live'],effective_s=g['effective'],raw_live_hz=g['n']/g['live'],measured_hz=obs,
                 measured_95_hz=poisson_ci(g['n'],g['effective']),independent_muon_hz=g['model_hz'],
                 model_mc_se_hz=g['mc_se_hz'],reference_scaled_hz=pred,
                 residual_hz=obs-pred,measured_ratio=obs/(ref['n']/ref['effective']),predicted_ratio=t)
        if name != refname:
            row['ratio_ci95']=ratio_interval(g['n'],g['effective'],ref['n'],ref['effective'])
            # Same random draws at all positions: include reference/target MC covariance.
            mc_ratio=standard_error(models[g['key'][:2]]-t*models[ref['key'][:2]])/ref['model_hz']
            row['ratio_mc_se']=mc_ratio
            row['scaled_stat_and_mc_se_hz']=pred*np.sqrt(1/ref['n']+(mc_ratio/t)**2)
            p=t*g['effective']/(t*g['effective']+ref['effective'])
            row['exact_conditional_p']=float(binomtest(g['n'],g['n']+ref['n'],p).pvalue)
        out.append(row)
    counts=np.array([g['n'] for g in groups.values()])
    means=np.array([g['effective']*g['model_hz'] for g in groups.values()])
    def gof(mu,df):
        d=float(2*np.sum(xlogy(counts,counts/mu)-(counts-mu)))
        return dict(deviance=max(0,d),df=df,asymptotic_p=float(chi2.sf(max(0,d),df)))
    return dict(reference=refname,pressure_correction=pressure,reference_scale=float(scale),reference_scale_count_rel_se=1/np.sqrt(ref['n']),
                stations=out,absolute_gof=gof(means,len(counts)),
                common_scale_profile_gof=gof(means*counts.sum()/means.sum(),len(counts)-1))

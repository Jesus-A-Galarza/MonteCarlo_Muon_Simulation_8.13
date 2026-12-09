from copy import deepcopy
from pathlib import Path
import numpy as np
from .engine import simulate, trace
from .geometry import rotation, OccupiedStation


def grid(cfg, position, xs, ys, n=2048, seed=813):
    local=deepcopy(cfg)
    original=local['positions'][position]['xyz_m']
    rows=[]
    for y in ys:
        for x in xs:
            local['positions'][position]['xyz_m']=[float(x),float(y),original[2]]
            try:
                v=simulate(local,position,n,seed)
            except OccupiedStation:
                v=dict.fromkeys(['open_muon_hz','pair_muon_hz','pair_mc_se_hz','transmission','transmission_mc_se','open_weighted_mass_g_cm2'])
            rows.append({k:v[k] for k in ['open_muon_hz','pair_muon_hz','pair_mc_se_hz','transmission','transmission_mc_se','open_weighted_mass_g_cm2']} |
                        dict(x_m=float(x),y_m=float(y),z_m=original[2]))
    return rows


def corners(box):
    sx,sy,sz=np.array(box['size_m'])/2
    local=np.array([[x,y,z] for z in [-sz,sz] for x,y in [(-sx,-sy),(sx,-sy),(sx,sy),(-sx,sy)]])
    return (local @ rotation(box).T + box['center_m']).tolist()


def scene(cfg, position, seed=813):
    from .detector import rays
    loc=cfg['positions'][position]
    det={**cfg['detector'],**loc.get('detector',{})}
    origin,direction,_,_=rays(det,loc['xyz_m'],2048,np.random.default_rng(seed))
    _,w,*_=trace(cfg,position,2048,seed)
    boxes=[dict(id=b['id'],material=b['material'],status=b.get('status','assumed'),corners=corners(b)) for b in cfg['solids']]
    top=max([loc['xyz_m'][2]+2.5]+[p[2]+.75 for b in boxes for p in b['corners']])
    rng=np.random.default_rng(seed+51)
    ids=rng.choice(len(w),size=7,p=w/w.sum()) if w.sum()>0 else []
    paths=[[origin[i].tolist(),(origin[i]+direction[i]*(top-origin[i,2])/direction[i,2]).tolist()] for i in ids]
    return dict(boxes=boxes,positions={k:v['xyz_m'] for k,v in cfg['positions'].items()},selected=position,rays=paths)


def compare_plot(result,path):
    import matplotlib.pyplot as plt
    rows=result['stations']
    fig,ax=plt.subplots(figsize=(6.4,3.6),layout='constrained')
    x=np.arange(len(rows)); y=np.array([g['measured_hz'] for g in rows])
    ci=np.array([g['measured_95_hz'] for g in rows]).T
    ax.errorbar(x-.08,y,[y-ci[0],ci[1]-y],fmt='o',color='#163e54',label='Measured · exact 95% interval')
    scaled=np.array([g['reference_scaled_hz'] for g in rows])
    err=[g.get('scaled_stat_and_mc_se_hz',0.) for g in rows]
    ax.errorbar(x+.08,scaled,yerr=err,fmt='D',color='#ba5c32',label='Reference-scaled prediction · 1 SE')
    ax.scatter(x+.08,[g['independent_muon_hz'] for g in rows],marker='x',color='#476952',label='Independent muon model')
    ax.set_xticks(x,[g['station'] for g in rows]); ax.set_ylabel('Live-time rate (Hz)')
    ax.legend(fontsize=8);ax.grid(axis='y',alpha=.2);fig.savefig(path,dpi=180);plt.close(fig)

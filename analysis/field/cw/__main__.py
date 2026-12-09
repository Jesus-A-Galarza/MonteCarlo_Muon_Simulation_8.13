"""Run from the project root, e.g. python -m cw simulate configs/baker.json --position lower."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from .config import load
from .engine import simulate,sensitivity,trace,difference
from .analysis import summarize,compare,feasibility
from .visual import grid,compare_plot


def output(obj,path):
    text=json.dumps(obj,indent=2,allow_nan=False)
    if path:
        Path(path).write_text(text+'\n')
    else:
        print(text)


def table(path, rows):
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
    for cmd in ['simulate','events','uncertainty','diff','map']:
        s=sub.add_parser(cmd);s.add_argument('config');s.add_argument('--position');s.add_argument('--rays',type=int,default=32768)
        s.add_argument('--seed',type=int,default=813);s.add_argument('--out',required=cmd in ('events','map'))
        if cmd=='simulate':s.add_argument('--single',action='store_true')
        if cmd=='uncertainty':s.add_argument('--draws',type=int,default=64)
        if cmd=='diff':s.add_argument('new_config')
        if cmd=='map':
            s.add_argument('--x',nargs=2,type=float,default=[-6,6]);s.add_argument('--y',nargs=2,type=float,default=[-6,6])
            s.add_argument('--steps',type=int,default=9)
    s=sub.add_parser('analyze');s.add_argument('file');s.add_argument('--min-mv',type=float);s.add_argument('--start-ms',type=float);s.add_argument('--out')
    s=sub.add_parser('compare');s.add_argument('manifest');s.add_argument('--out');s.add_argument('--plot');s.add_argument('--rays',type=int,default=32768)
    s=sub.add_parser('feasibility');s.add_argument('--wall-hz',type=float,required=True);s.add_argument('--out')
    s=sub.add_parser('gui');s.add_argument('--port',type=int,default=8765)
    a=p.parse_args()
    if a.action=='gui':
        from .server import serve
        return serve(a.port)
    if a.action=='analyze':return output(summarize(a.file,a.min_mv,a.start_ms),a.out)
    if a.action=='feasibility':return output([feasibility(a.wall_hz,h) for h in [6,12,24,36,48]],a.out)
    if a.action=='compare':
        result=compare(load(a.manifest),Path(a.manifest).parent,a.rays)
        if a.plot:compare_plot(result,a.plot)
        return output(result,a.out)
    cfg=load(a.config);pos=a.position or next(iter(cfg['positions']))
    if a.action=='simulate':return output(simulate(cfg,pos,a.rays,a.seed,a.single),a.out)
    if a.action=='uncertainty':return output(sensitivity(cfg,pos,a.draws,a.rays,a.seed),a.out)
    if a.action=='diff':return output(difference(cfg,load(a.new_config),pos,a.rays,a.seed),a.out)
    if a.action=='map':
        if a.steps < 1: raise ValueError("steps must be positive")
        return table(a.out,grid(cfg,pos,np.linspace(*a.x,a.steps),np.linspace(*a.y,a.steps),a.rays,a.seed))
    result=trace(cfg,pos,a.rays,a.seed,events=True)
    np.savetxt(a.out,np.column_stack(list(result.values())),delimiter=',',header=','.join(result),comments='')


if __name__=='__main__':
    main()

"""Make two non-overlapping segments of the example for a same-stream stability check."""
from pathlib import Path
import json
import argparse
import os

def build(raw,out,reference_config):
    out.mkdir(parents=True,exist_ok=True)
    with raw.open() as f:
        lines=f.readlines()
    hdr=[l for l in lines if l.startswith('#')]
    vals=[l for l in lines if l.strip() and not l.startswith('#')]
    ticks=[float(l.split('\t')[3]) for l in vals]
    end=next(i for i,t in enumerate(ticks) if t>=ticks[-1]/2)
    names=['early','late']
    for name,rows in zip(names,[vals[:end],vals[end:]]):
        (out/(name+'.txt')).write_text(''.join(hdr+rows))
    runs=[dict(station=name,file=name+'.txt',config=os.path.relpath(reference_config,out),position='reference',start_ms=t)
          for name,t in zip(names,[0,ticks[end-1]])]
    (out/'control.json').write_text(json.dumps(dict(reference='early',runs=runs),indent=2)+'\n')
    return out/'control.json'

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('output',type=Path);args=a.parse_args()
    here=Path(__file__).resolve().parent
    print(build(here/'FileC031.txt',args.output.resolve(),here.parent/'configs/open_sky.json'))

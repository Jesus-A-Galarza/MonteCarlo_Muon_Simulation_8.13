"""Small loopback GUI. All editable configurations and downloads stay in the browser."""
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
import json
import numpy as np
from .config import load,validate
from .engine import simulate
from .visual import grid,scene

ROOT=Path(__file__).resolve().parent


class Handler(BaseHTTPRequestHandler):
    def reply(self,data,mime='application/json',status=200):
        raw=data if isinstance(data,bytes) else json.dumps(data,allow_nan=False).encode()
        self.send_response(status);self.send_header('Content-Type',mime);self.send_header('Content-Length',str(len(raw)))
        self.end_headers();self.wfile.write(raw)

    def do_GET(self):
        if self.path=='/':
            return self.reply((ROOT/'interface.html').read_bytes(),'text/html; charset=utf-8')
        if self.path=='/examples':
            return self.reply({x.stem:load(x) for x in sorted((ROOT.parent/'configs').glob('*.json'))})
        if self.path=='/materials':
            return self.reply(load(ROOT/'materials.json'))
        self.reply({'error':'Unknown route'},status=404)

    def do_POST(self):
        try:
            length=int(self.headers.get('Content-Length',0))
            if not 0<length<=300000:raise ValueError("Configuration is missing or too large")
            data=json.loads(self.rfile.read(length));cfg=data['config'];pos=data['position']
            if len(cfg['solids'])>128:raise ValueError("Use the CLI for geometries larger than 128 solids")
            validate(cfg)
            if pos not in cfg['positions']:raise ValueError("Select an existing station")
            n=int(data.get('n',8192));seed=int(data.get('seed',813))
            if not 128<=n<=131072:raise ValueError("Choose 128 to 131072 rays")
            if self.path=='/run':
                result=simulate(cfg,pos,n,seed,True)
                return self.reply(dict(result=result,scene=scene(cfg,pos,seed)))
            if self.path=='/map':
                extent=float(data.get('extent',8));steps=int(data.get('steps',7))
                if not 0<extent<=1000 or not 2<=steps<=15:raise ValueError("Grid needs 2–15 steps and a positive half-width")
                x,y,_=cfg['positions'][pos]['xyz_m']
                return self.reply(grid(cfg,pos,x+np.linspace(-extent,extent,steps),y+np.linspace(-extent,extent,steps),min(n,4096),seed))
            self.reply({'error':'Unknown route'},status=404)
        except (ValueError,KeyError,TypeError,IndexError,OverflowError) as e:
            self.reply({'error':str(e)},status=400)


def serve(port=8765):
    server=ThreadingHTTPServer(('127.0.0.1',port),Handler)
    print(f'Open http://127.0.0.1:{server.server_port} in your browser. Ctrl+C stops the server.',flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()

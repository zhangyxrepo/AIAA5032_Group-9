#!/usr/bin/env python3
"""Sequential checkpoint evaluation with separate Python envs. Resume execution errors only."""
import argparse, json, os, subprocess, time, socket
from pathlib import Path


def wait_server(proc,port,timeout):
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        if proc.poll() is not None:raise RuntimeError('policy server exited; check log')
        try:
            with socket.create_connection(('127.0.0.1',port),timeout=1):return
        except OSError:time.sleep(1)
    raise TimeoutError('policy server startup timeout')


def main():
    p=argparse.ArgumentParser();p.add_argument('--jobs',required=True);p.add_argument('--openpi-python',required=True);p.add_argument('--sim-python',required=True);p.add_argument('--calibration',required=True);p.add_argument('--backend',default='safety_vla.hazard_backend:create_sim');p.add_argument('--config',default='configs/training.json');p.add_argument('--tasks',default='configs/tasks.json');p.add_argument('--port',type=int,default=8000);p.add_argument('--device',default='cuda');p.add_argument('--startup-timeout',type=float,default=1200);p.add_argument('--allow-small',action='store_true');a=p.parse_args();rows=[json.loads(x) for x in Path(a.jobs).read_text().splitlines() if x.strip()]
    for r in rows:
        out=Path(r['output']);out.parent.mkdir(parents=True,exist_ok=True)
        if (out/'metrics.json').exists():
            # Verify rather than rerun an already scored episode set.
            subprocess.run([a.sim_python,'-c','from safety_vla.analyze import audit; import sys,json; audit(sys.argv[1],expected=json.loads(sys.argv[2]))',str(out),json.dumps(r)],check=True);continue
        if not (Path(r['checkpoint'])/'model.safetensors').is_file():raise FileNotFoundError(r['checkpoint'])
        with socket.socket() as sock:
            if sock.connect_ex(('127.0.0.1',a.port))==0:raise RuntimeError('port already occupied')
        with (out.parent/(r['job_id']+'.server.log')).open('a') as f:
            proc=subprocess.Popen([a.openpi_python,'-m','safety_vla.serve','--checkpoint',r['checkpoint'],'--method',r['method'],'--step',str(r['step']),'--device',a.device,'--port',str(a.port)],stdout=f,stderr=subprocess.STDOUT)
            try:
                wait_server(proc,a.port,a.startup_timeout)
                cmd=[a.sim_python,'-m','safety_vla.pipeline','--config',a.config,'--tasks',a.tasks,'evaluate','--split',r['split'],'--method',r['method'],'--step',str(r['step']),'--scenes',r['scenes'],'--backend',a.backend,'--calibration',a.calibration,'--output',str(out),'--port',str(a.port)]
                if a.allow_small:cmd.append('--allow-small')
                if (out/'protocol.json').exists():cmd.append('--resume')
                subprocess.run(cmd,check=True)
            finally:
                proc.terminate()
                try:proc.wait(timeout=30)
                except subprocess.TimeoutExpired:proc.kill();proc.wait()
if __name__=='__main__':main()

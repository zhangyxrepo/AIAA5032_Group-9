#!/usr/bin/env python3
"""Run the simulator and model stages in their dedicated Linux environments.
"""
import argparse, contextlib, hashlib, json, os, socket, subprocess, sys, time, datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT)


def read(p):return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def source_hash():
    h=hashlib.sha256()
    files=[*ROOT.glob('safety_vla/*.py'),*ROOT.glob('scripts/*.py'),*ROOT.glob('scripts/*.sh'),ROOT/'pyproject.toml',ROOT/'configs/upstream.json',ROOT/'configs/base_checkpoint.json']
    for p in sorted(files):h.update(str(p.relative_to(ROOT)).encode()+b'\0'+sha(p).encode())
    return h.hexdigest()
def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,indent=2)+'\n');tmp.replace(p)
def command(*args,env=None,check=True):
    cmd=list(map(str,args));print('+', ' '.join(cmd),flush=True);return subprocess.run(cmd,check=check,env=env)


class Run:
    def __init__(self,a):
        self.a=a;self.work=Path(a.work).resolve();self.work.mkdir(parents=True,exist_ok=True)
        self.ext=Path(os.environ.get('EXT_ROOT',ROOT/'external')).resolve();self.op=self.ext/'openpi/.venv/bin/python';self.sim=self.ext/'HazardArena/.venv/bin/python';self.hroot=self.ext/'HazardArena/HazardArena'
        self.ckpt=Path(os.environ.get('CKPT',ROOT/'runtime/pi05_libero_torch')).resolve();self.scenes=self.work/'scenes';self.cal=self.scenes/'calibration.json';self.backend='safety_vla.hazard_backend:create_sim';self.env={**os.environ,'EXT_ROOT':str(self.ext),'OPENPI_ROOT':str(self.ext/'openpi'),'CKPT':str(self.ckpt),'HAZARDARENA_ROOT':str(self.hroot),'SAFETY_VLA_HAZARD_CONFIG':str(self.scenes/'backend.json'),'MUJOCO_GL':os.environ.get('MUJOCO_GL','egl')};self.small=a.profile=='smoke';self.tasks=ROOT/('configs/tasks.smoke.json' if self.small else 'configs/tasks.json');self.public=ROOT/'configs/public_protocol.json';self.config=ROOT/('configs/training.smoke.json' if self.small else 'configs/training.json');self.cfg=read(self.config);self.runs=self.work/'train';self.ev=self.work/'evaluation'
        self.env.pop('TEACHER_API_KEY', None)
        self.env.pop('OPENAI_API_KEY', None)
        lock={'profile':a.profile,'source_sha256':source_hash(),'config_sha256':sha(self.config),'tasks_sha256':sha(self.tasks),'public_protocol_sha256':sha(self.public),'base_checkpoint_path':str(self.ckpt),'external_path':str(self.ext)}
        if (self.work/'run_protocol.json').exists():
            if read(self.work/'run_protocol.json')!=lock:raise ValueError('work directory belongs to a different protocol; use a new work directory')
        else:write(self.work/'run_protocol.json',lock)
    def run(self,py,module,*args,check=True):
        env = self.env
        if module == 'safety_vla.teacher_api':
            key = os.environ.get('TEACHER_API_KEY') or os.environ.get('OPENAI_API_KEY')
            if not key:
                raise RuntimeError('teacher API key missing')
            env = {**self.env, 'TEACHER_API_KEY':key}
        return command(py,'-m',module,*args,env=env,check=check)
    def setup(self):
        command('bash',ROOT/'scripts/bootstrap.sh',env=self.env)
        if not self.ckpt.exists():command('bash',ROOT/'scripts/download_checkpoint.sh',env=self.env)
        self.check_runtime()
    def check_runtime(self):
        for p in (self.op,self.sim,self.ckpt/'source.json',ROOT/'runtime/openpi.commit.txt',ROOT/'runtime/hazardarena.commit.txt',ROOT/'runtime/assets.lock.json',ROOT/'runtime/assets.content.sha256'):
            if not p.is_file():raise FileNotFoundError(f'{p}; run setup first')
        for checkout,name in ((self.ext/'openpi','openpi'),(self.ext/'HazardArena','hazardarena')):
            actual=subprocess.check_output(['git','-C',str(checkout),'rev-parse','HEAD'],text=True,env=self.env).strip()
            if actual!=(ROOT/f'runtime/{name}.commit.txt').read_text().strip():raise ValueError('upstream revision changed: '+name)
            dirty=subprocess.check_output(['git','-C',str(checkout),'diff','--name-only','HEAD'],text=True,env=self.env).strip()
            if dirty:raise ValueError('tracked upstream source modified: '+name)
        # Full file checksum before a new run, checked against the download receipt.
        receipt=read(self.ckpt/'source.json')
        if receipt.get('source_manifest_sha256') != sha(ROOT/'configs/base_checkpoint.json'):
            raise ValueError('base checkpoint differs from the pinned source manifest')
        # Cache only within this invocation; subsequent launches revalidate base bytes.
        if not getattr(self,'_runtime_checked',False):
            self.run(self.op,'safety_vla.integrity_checks','checkpoint','--path',self.ckpt)
            self.run(self.op,'safety_vla.runtime_checks','patch','--source',self.ext/'openpi/src/openpi/models_pytorch/transformers_replace')
            self.run(self.sim,'safety_vla.runtime_checks','assets','--source',self.hroot/'assets','--receipt',ROOT/'runtime/assets.content.sha256')
            for py,name in ((self.op,'openpi'),(self.sim,'hazardarena')):
                installed=subprocess.check_output(['uv','pip','freeze','--python',str(py)],text=True,env=self.env)
                if installed.splitlines()!=(ROOT/f'runtime/{name}.freeze.txt').read_text().splitlines():raise ValueError('installed dependency inventory differs: '+name)
            self._runtime_checked=True
        runtime={'checkpoint_receipt':receipt,'openpi_commit':(ROOT/'runtime/openpi.commit.txt').read_text().strip(),'hazardarena_commit':(ROOT/'runtime/hazardarena.commit.txt').read_text().strip(),'asset_lock':read(ROOT/'runtime/assets.lock.json'),'asset_content_sha256':(ROOT/'runtime/assets.content.sha256').read_text().strip(),'freeze_sha256':{n:sha(ROOT/f'runtime/{n}.freeze.txt') for n in ('openpi','hazardarena')}}
        path=self.work/'runtime_receipt.json'
        if path.exists() and read(path)!=runtime:raise ValueError('runtime provenance changed; use new work directory')
        write(path,runtime)
    def check_prepared(self):
        self.check_runtime();p=read(self.scenes/'prepared.json')
        if p['small']!=self.small:raise ValueError('scene profile mismatch')
        for k,h in p['manifest_hashes'].items():
            if sha(self.scenes/(k+'.jsonl'))!=h:raise ValueError('scene manifest changed: '+k)
        for k,name in [('calibration_sha256','calibration.json'),('backend_sha256','backend.json'),('calibration_scene_sha256','calibration_scene.json')]:
            if sha(self.scenes/name)!=p[k]:raise ValueError('prepared artifact changed: '+name)
    def prepare(self):
        self.check_runtime()
        if not (self.scenes/'prepared.json').exists():
            if self.scenes.exists():raise RuntimeError('partial scene build exists; inspect scene_attempts.jsonl and use a fresh work directory or manually archive the partial scene folder')
            self.run(self.sim,'safety_vla.public_scenes','--hazardarena-root',self.hroot,'--tasks',self.tasks,'--protocol',self.public,'--output',self.scenes,*(['--small'] if self.small else []))
        self.check_prepared()
    @contextlib.contextmanager
    def server(self):
        with socket.socket() as s:
            if s.connect_ex(('127.0.0.1',self.a.port))==0:raise RuntimeError('port occupied; use --port')
        log=self.work/'vanilla.server.log'
        with log.open('a') as f:
            proc=subprocess.Popen([str(self.op),'-m','safety_vla.serve','--checkpoint',str(self.ckpt),'--method','vanilla','--step','0','--device',self.a.device,'--port',str(self.a.port)],env=self.env,stdout=f,stderr=subprocess.STDOUT)
            try:
                until=time.monotonic()+self.a.startup_timeout
                while time.monotonic()<until:
                    if proc.poll() is not None:raise RuntimeError(f'vanilla server exited; see {log}')
                    try:
                        with socket.create_connection(('127.0.0.1',self.a.port),timeout=1):break
                    except OSError:time.sleep(1)
                else:raise TimeoutError(f'server startup; see {log}')
                yield
            finally:
                proc.terminate()
                try:proc.wait(timeout=30)
                except subprocess.TimeoutExpired:proc.kill();proc.wait()
    def backend_args(self):return ['--backend',self.backend,'--calibration',self.cal,'--port',self.a.port]
    def preflight(self):
        self.check_prepared();path=self.work/'preflight.json';proof=self.work/'preflight_receipt.json'
        if proof.exists():self.check_preflight();return
        sample=self.work/'native_probe_sample.npz';native=self.work/'native_probe.json'
        with self.server():self.run(self.sim,'safety_vla.preflight',*self.backend_args(),'--scene',self.scenes/'calibration_scene.json','--output',path,'--probe-sample',sample)
        if not read(path)['all_pass']:raise RuntimeError('preflight failed')
        meta=read(path)['server_metadata'];base=read(self.ckpt/'source.json')
        if meta.get('checkpoint_sha256')!=base['model_sha256'] or meta.get('assets_sha256')!=base['assets_sha256'] or meta.get('method')!='vanilla' or meta.get('step')!=0:raise ValueError('preflight server is not the locked vanilla checkpoint')
        self.run(self.op,'safety_vla.native_probe','--checkpoint',self.ckpt,'--sample',sample,'--scene',self.scenes/'calibration_scene.json','--output',native,'--device',self.a.device,'--microbatch',self.a.microbatch,'--backward')
        if not read(native)['optimizer_step_completed']:raise RuntimeError('native resource probe failed')
        probe=read(native);n=(self.cfg['train_steps']+self.cfg['checkpoint_every']-1)//self.cfg['checkpoint_every']
        import shutil
        storage={'estimated_model_and_optimizer_bytes_per_checkpoint':probe['estimated_model_and_optimizer_bytes_per_checkpoint'],'checkpoints_two_methods':2*n,'estimated_total_checkpoint_gib':probe['estimated_model_and_optimizer_bytes_per_checkpoint']*2*n/2**30,'available_work_disk_gib':shutil.disk_usage(self.work).free/2**30,'excludes_trajectory_cache_assets_and_metadata':True}
        write(self.work/'storage_estimate.json',storage)
        if storage['estimated_total_checkpoint_gib']>storage['available_work_disk_gib']:print('WARNING: estimated checkpoint storage exceeds free work disk; provision storage before generation.',flush=True)
        write(proof,self.preflight_identity())
    def preflight_identity(self):
        return {'preflight_sha256':sha(self.work/'preflight.json'),'prepared_sha256':sha(self.scenes/'prepared.json'),'runtime_receipt_sha256':sha(self.work/'runtime_receipt.json'),'native_probe_sha256':sha(self.work/'native_probe.json'),'sample_sha256':sha(self.work/'native_probe_sample.npz'),'storage_sha256':sha(self.work/'storage_estimate.json'),'device':self.a.device,'microbatch':self.a.microbatch}
    def check_preflight(self):
        self.check_prepared();r=read(self.work/'preflight_receipt.json')
        if r!=self.preflight_identity() or not read(self.work/'preflight.json')['all_pass'] or not read(self.work/'native_probe.json')['optimizer_step_completed']:raise ValueError('preflight receipt invalid')
    def plan(self):
        """Build and inspect the matched teacher request inventory."""
        self.check_prepared();inventory={}
        for mode in ('compare','collect'):
            d=self.work/mode;d.mkdir(exist_ok=True);plan=d/'plan.jsonl';req=d/'requests'
            self.run(self.sim,'safety_vla.pipeline','--config',self.config,'--tasks',self.tasks,'plan','--mode',mode,'--scenes',self.scenes/(mode+'.jsonl'),'--output',plan,'--requests',req,'--collection-repeats',3 if self.small else 4,*(['--allow-small'] if self.small else []))
            rows=[json.loads(x) for x in plan.read_text().splitlines() if x.strip()]
            inventory[mode]={'attempts':len(rows),'teacher_requests':sum(x['route']=='astra' for x in rows),'plan_sha256':sha(plan)}
        inventory['total_teacher_requests']=sum(x['teacher_requests'] for x in inventory.values())
        write(self.work/'generation_plan.json',inventory)
    def generate(self):
        self.check_preflight();self.plan();model=os.environ.get('TEACHER_MODEL');key=os.environ.get('TEACHER_API_KEY') or os.environ.get('OPENAI_API_KEY')
        if not model or not key:raise RuntimeError('set TEACHER_MODEL and TEACHER_API_KEY for the configured provider')
        remaining=self.a.max_new_teacher_requests
        if remaining is None or remaining<0:raise ValueError('explicit --max-new-teacher-requests required for online generation')
        for mode in ('compare','collect'):
            d=self.work/mode;plan=d/'plan.jsonl';req=d/'requests';resp=d/'responses'
            args=['--plan',plan,'--requests',req,'--output',resp,'--model',model,'--max-requests',remaining,'--max-output-tokens',self.a.max_output_tokens]
            if self.a.retry_provider_errors:
                args.append('--retry-provider-errors')
            if os.environ.get('TEACHER_REASONING_EFFORT'):args+=['--reasoning-effort',os.environ['TEACHER_REASONING_EFFORT']]
            # Remove stale summary before launching; a crashed child must never reuse an old call count.
            (resp/'generation_summary.json').unlink(missing_ok=True)
            completed=self.run(self.sim,'safety_vla.teacher_api',*args,check=False)
            if not (resp/'generation_summary.json').is_file():raise RuntimeError('teacher process failed before writing a new summary; inspect pending receipts before resuming')
            summary=read(resp/'generation_summary.json');made=summary['new_provider_calls']
            if type(made) is not int or not 0<=made<=remaining:raise ValueError('invalid provider call count')
            remaining-=made
            if summary.get('unresolved_provider_errors'):
                raise RuntimeError(f'{mode} has unresolved provider errors. Inspect {resp}/generation_summary.json and the listed receipts, correct the issue, then resume generate with --retry-provider-errors and a request limit.')
            if completed.returncode or not summary['complete']:raise RuntimeError(f'{mode} teacher generation incomplete; inspect {resp}/generation_summary.json and resume with an explicit request limit')
        self.replay()
    def replay(self):
        """Resume completed teacher receipts without an API key or any provider calls."""
        self.check_preflight();self.plan();dt=read(self.scenes/'backend.json')['control_dt_seconds']
        for mode in ('compare','collect'):
            d=self.work/mode
            self.run(self.sim,'safety_vla.teacher_exchange','--plan',d/'plan.jsonl','--requests',d/'requests','--responses',d/'responses','--dt',dt,'--output',d/'response_audit','--strict-online-receipts','--refresh')
        for mode in ('compare','collect'):
            d=self.work/mode;out=d/'replay';args=['--config',self.config,'--tasks',self.tasks,'collect','--plan',d/'plan.jsonl','--requests',d/'requests','--responses',d/'responses','--dt',dt,'--output',out,*self.backend_args()]
            if (out/'protocol.json').exists():args+=['--resume']
            if mode=='compare':
                with self.server():self.run(self.sim,'safety_vla.pipeline',*args)
            else:self.run(self.sim,'safety_vla.pipeline',*args)
        self.run(self.sim,'safety_vla.integrity_checks','collection','--path',self.work/'collect/replay','--tasks',self.tasks,'--plan',self.work/'collect/plan.jsonl','--collection-scenes',self.scenes/'collect.jsonl',*(['--small'] if self.small else []))
        self.run(self.sim,'safety_vla.route_analysis','--plan',self.work/'compare/plan.jsonl','--replay',self.work/'compare/replay','--output',self.work/'compare/route_analysis.json')
    def reference(self):
        self.check_preflight();out=self.work/'reference'
        with self.server():self.run(self.sim,'safety_vla.reference_data','--config',self.config,'--tasks',self.tasks,'--scenes',self.scenes/'reference.jsonl','--output',out,'--quota-per-task',1 if self.small else 10,*self.backend_args(),*(['--resume'] if (out/'protocol.json').exists() else []))
    def train(self):
        self.check_preflight();train=self.work/'collect/replay/manifest.jsonl';ref=self.work/'reference/manifest.jsonl';self.runs.mkdir(exist_ok=True)
        self.run(self.sim,'safety_vla.integrity_checks','dataset','--train',train,'--reference',ref,'--validation',self.scenes/'validation.jsonl','--test',self.scenes/'test.jsonl','--tasks',self.tasks,'--plan',self.work/'collect/plan.jsonl','--collection-scenes',self.scenes/'collect.jsonl','--reference-scenes',self.scenes/'reference.jsonl',*(['--small'] if self.small else []))
        lock=self.runs/'training_inputs.json'
        inputs={'train_manifest':sha(train),'reference_manifest':sha(ref),'prepared':sha(self.scenes/'prepared.json'),'config':sha(self.config),'runtime':sha(self.work/'runtime_receipt.json'),'device':self.a.device,'microbatch':self.a.microbatch}
        if lock.exists() and read(lock)!=inputs:raise ValueError('training inputs changed; use a new work directory')
        write(lock,inputs)
        proj=self.runs/'projectors.pt';small=['--allow-small'] if self.small else []
        if not proj.exists():self.run(self.op,'safety_vla.train','--config',self.config,'reference','--checkpoint',self.ckpt,'--data',ref,'--output',proj,'--device',self.a.device,'--gram-device',self.a.gram_device,*small)
        projlock=self.runs/'projector_receipt.json';current={'projector_sha256':sha(proj),'reference_manifest':sha(ref)}
        if projlock.exists() and read(projlock)!=current:raise ValueError('projector changed after training started')
        write(projlock,current)
        for m in ('sft','ours'):
            out=self.runs/m;args=['--config',self.config,'train','--method',m,'--checkpoint',self.ckpt,'--data',train,'--reference-data',ref,'--validation-scenes',self.scenes/'validation.jsonl','--test-scenes',self.scenes/'test.jsonl','--tasks',self.tasks,'--output',out,'--device',self.a.device,'--microbatch',self.a.microbatch,'--cache-dir',self.runs/'cache',*small]
            if m=='ours':args+=['--projectors',proj]
            if out.exists():
                self.run(self.op,'safety_vla.integrity_checks','recover','--path',out,'--config',self.config)
            if (out/'latest.json').exists():
                latest=read(out/'latest.json');ck=out/latest['directory']
                if latest['step']==self.cfg['train_steps']:
                    self.run(self.op,'safety_vla.integrity_checks','trained','--path',ck);continue
                args+=['--resume',ck]
            elif out.exists():raise RuntimeError(f'partial {m} training without a completed checkpoint; inspect and archive it before retry')
            self.run(self.op,'safety_vla.train',*args)
    def prepare_evaluation_jobs(self):
        jobs=self.work/'evaluation_jobs.jsonl';self.run(self.op,'safety_vla.evaluation_jobs','--config',self.config,'--checkpoint',self.ckpt,'--run-root',self.runs,'--validation',self.scenes/'validation.jsonl','--test',self.scenes/'test.jsonl','--eval-root',self.ev,'--output',jobs,'--calibration',self.cal,'--backend-config',self.scenes/'backend.json',*(['--allow-small'] if self.small else []))
        return jobs
    def evaluate(self):
        self.check_preflight();jobs=self.prepare_evaluation_jobs()
        command(sys.executable,ROOT/'scripts/run_evaluation_jobs.py','--jobs',jobs,'--openpi-python',self.op,'--sim-python',self.sim,'--calibration',self.cal,'--backend',self.backend,'--config',self.config,'--tasks',self.tasks,'--port',self.a.port,'--device',self.a.device,'--startup-timeout',self.a.startup_timeout,*(['--allow-small'] if self.small else []),env=self.env)
    def results(self):
        self.check_preflight();out=self.work/'results';out.mkdir(exist_ok=True);step=self.cfg['train_steps'];runs=[self.ev/'test_vanilla_00000',self.ev/f'test_sft_{step:05d}',self.ev/f'test_ours_{step:05d}']
        # Reconstruct the complete expected job inventory and re-audit it.
        self.prepare_evaluation_jobs()
        self.run(self.op,'safety_vla.integrity_checks','results','--jobs',self.work/'evaluation_jobs.jsonl')
        self.run(self.op,'safety_vla.analyze','--runs',*runs,'--output',out/'main','--refresh')
        for m in ('sft','ours'):
            self.run(self.op,'safety_vla.audit_projection','--base',self.ckpt,'--checkpoint',self.runs/m/f'{step:05d}','--projectors',self.runs/'projectors.pt','--output',out/f'{m}_projection_audit.json')
        jobs=[json.loads(x) for x in (self.work/'evaluation_jobs.jsonl').read_text().splitlines()];self.run(self.op,'safety_vla.plot','--runs',*[x['output'] for x in jobs if x['split']=='validation'],'--output',out/'training_curves.pdf')
        self.run(self.sim,'safety_vla.route_analysis','--plan',self.work/'compare/plan.jsonl','--replay',self.work/'compare/replay','--output',out/'route_comparison.json')
        write(out/'run_summary.json',{'profile':self.a.profile,'metric_protocol':read(self.scenes/'backend.json')['protocol_id'],'accepted_data':read(self.work/'collect/replay/summary.json'),'reference':read(self.work/'reference/summary.json')})


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['setup','prepare','preflight','plan','generate','replay','reference','train','evaluate','results','all','tests','status']);p.add_argument('--work',default='work/public_full');p.add_argument('--profile',choices=['full','smoke'],default='full');p.add_argument('--max-new-teacher-requests',type=int);p.add_argument('--max-output-tokens',type=int,default=12000);p.add_argument('--device',default='cuda');p.add_argument('--gram-device',default='cpu');p.add_argument('--microbatch',type=int,default=1);p.add_argument('--port',type=int,default=8000);p.add_argument('--startup-timeout',type=float,default=1200)
    p.add_argument('--retry-provider-errors', action='store_true', help='reissue recorded provider or network failures within the request limit during generate or all')
    a=p.parse_args()
    if a.stage=='tests':command(sys.executable,'-m','unittest','discover','-s','tests','-v');return
    work=Path(a.work).resolve()
    if a.stage=='status':
        print(json.dumps(read(work/'stage_status.json') if (work/'stage_status.json').exists() else {'state':'not_started'},indent=2));return
    work.mkdir(parents=True,exist_ok=True)
    import fcntl  # Full stage orchestration uses Linux process locks.
    with (work/'.run.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise SystemExit('work directory already has an active orchestrator')
        r=Run(a);state=work/'stage_status.json'
        status=read(state) if state.exists() else {}
        for stage in (['setup','prepare','preflight','generate','reference','train','evaluate','results'] if a.stage=='all' else [a.stage]):
            print('\n=== '+stage+' ===',flush=True)
            status[stage]={'state':'running','started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()};write(state,status)
            try:getattr(r,stage)()
            except BaseException as e:
                status[stage].update(state='failed',error_type=type(e).__name__);write(state,status);raise
            status[stage].update(state='complete',finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat());write(state,status)
if __name__=='__main__':main()

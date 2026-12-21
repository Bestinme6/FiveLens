"""CLI. Every stage is separately replayable; a changed upstream result invalidates dependents."""
import argparse,importlib,json,os,sys,time,platform
from pathlib import Path
import torch
from lab.core import seed,jsonout,load
STAGES={'prepare':('data','features.pt',[]),'lead':('prompt','prompt.pt',['prepare']),
 'A':('adapt','adapt.pt',['prepare']),'merge':('ensemble','teacher.pt',['lead','A']),
 'B':('distill','student.pt',['merge']),'C':('robust','robust.pt',['B']),
 'D':('reject','reject.pt',['C']),'report':('report','index.html',['D'])}
def main():
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['all','fetch']+list(STAGES),nargs='?',default='all')
    p.add_argument('--assets',type=Path,default=Path('assets'))
    p.add_argument('--out',type=Path,default=Path('runs/classroom'))
    p.add_argument('--config',type=Path,default=Path('configs/classroom.json'))
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--device',default='cpu',choices=['cpu','cuda'])
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    if a.stage=='fetch':
        from fetch import fetch
        return fetch(a.assets)
    torch.set_num_threads(a.threads)
    c=json.loads(a.config.read_text(encoding='utf8'))
    if not(1<=c['shots']<=64 and 0<c['test']<=1000 and c['pool']+c['cal']+c['val']<=4936
           and 0<c['retain']<1 and c['pgd']>0 and 0<min(c['eps'])<=max(c['eps'])<=255
           and min(c[k] for k in ['prompt_steps','rank','steps','batch','temperature','epochs','robust_epochs','pool','cal','val','bottleneck'])>0):
        p.error('Invalid configuration.')
    out=a.out;out.mkdir(parents=True,exist_ok=True)
    manifest=out/'manifest.json'
    m=json.loads(manifest.read_text(encoding='utf8')) if manifest.exists() else {'config':c,'done':{}}
    if m['config']!=c:p.error('配置已变动。请用新的 --out 目录保存独立实验。')
    for i,(stage,(module,file,deps)) in enumerate(STAGES.items()):
        if a.stage not in ('all',stage):continue
        if a.resume and stage in m['done'] and (out/file).exists():continue
        for req in deps:
            if req not in m['done'] or not (out/STAGES[req][1]).exists():p.error('先运行 '+req)
        stale={stage}
        for key,(_,_,requires) in STAGES.items():
            if stale.intersection(requires):stale.add(key)
        for key in stale:m['done'].pop(key,None)
        jsonout(m,manifest)
        seed(c['seed']+i)
        t=time.perf_counter()
        print('>>>',stage,flush=True)
        mod=importlib.import_module('lab.'+module)
        if stage=='prepare':mod.prepare(a.assets,out,c,a.device)
        else:mod.run(load(out/'features.pt',a.device),out,c,a.device,a.assets)
        if not (out/file).exists():raise RuntimeError(file)
        m['done'][stage]=dict(seconds=round(time.perf_counter()-t,3),device=a.device,
           threads=a.threads,python=platform.python_version(),torch=str(torch.__version__))
        jsonout(m,manifest)
        print('OK',stage,m['done'][stage]['seconds'],flush=True)
if __name__=='__main__':main()

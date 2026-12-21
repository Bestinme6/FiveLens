"""Combine independently trained leader and A runs, after checking data identity."""
from pathlib import Path
import argparse,json,shutil,torch
from lab.core import load,jsonout
p=argparse.ArgumentParser()
p.add_argument('leader',type=Path)
p.add_argument('adapt',type=Path)
p.add_argument('dest',type=Path)
a=p.parse_args()
left,right=[json.loads((src/'manifest.json').read_text(encoding='utf8')) for src in (a.leader,a.adapt)]
if 'lead' not in left['done'] or 'A' not in right['done']:p.error('Both trained branches required.')
x,y=[load(src/'features.pt') for src in (a.leader,a.adapt)]
for k in ['x','y','f','w','texts','neg','rows','z']:
    if not torch.equal(x[k],y[k]):p.error('Different feature banks: '+k)
for k in x['split']:
    if not torch.equal(x['split'][k],y['split'][k]):p.error('Split mismatch: '+k)
if x['scale']!=y['scale']:p.error('CLIP scale mismatch')
cfg=left['config'].copy()
for k in ['rank','alpha','blend','bottleneck','steps']:cfg[k]=right['config'][k]
a.dest.mkdir(parents=True,exist_ok=False)
for src,name in [(a.leader,'features.pt'),(a.leader,'prompt.pt'),(a.adapt,'adapt.pt')]:
    shutil.copyfile(src/name,a.dest/name)
m=dict(config=cfg,done={'prepare':left['done']['prepare'],'lead':left['done']['lead'],'A':right['done']['A']})
jsonout(m,a.dest/'manifest.json');jsonout(cfg,a.dest/'config.json')
print(f'python run.py all --resume --out "{a.dest}" --config "{a.dest}/config.json"')

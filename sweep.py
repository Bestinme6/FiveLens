"""Randomized repeated few-shot comparison. Same validation/test images for every run."""
from pathlib import Path
import argparse,csv,json,torch,numpy as np
from lab import data,prompt,adapt,ensemble
from lab.core import K,load,norm,accuracy,seed,jsonout

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=Path('runs/classroom'))
    p.add_argument('--assets',type=Path,default=Path('assets'))
    p.add_argument('--seeds',nargs='+',type=int,default=[11,37,89])
    p.add_argument('--device',default='cpu')
    a=p.parse_args();out=a.out;dev=a.device
    torch.set_num_threads(4)
    c=json.loads((out/'manifest.json').read_text())['config']
    base=load(out/'features.pt',dev)
    all64=data.sample(a.assets,{**c,'shots':64})
    support=all64['split']['support']
    for key in ('val','cal','pool','test','ood'):
        assert torch.equal(base['rows'][base['split'][key]].cpu(),all64['rows'][all64['split'][key]])
    with torch.no_grad():
        visual=data.backbone(a.assets,dev).visual
        z=[]
        hook=visual.ln_post.register_forward_hook(lambda m,i,x:z.append(x))
        for batch in all64['x'][support].split(c['batch']):visual(data.pixels(batch.to(dev)))
        hook.remove()
        z=torch.cat(z);del visual
    rows=[]
    from tempfile import TemporaryDirectory
    with TemporaryDirectory(dir=out) as tmp:
        path=Path(tmp)
        for s in a.seeds:
            rng=np.random.default_rng(s)
            orders=np.stack([rng.permutation(64)+i*64 for i in range(K)])
            for shots in [1,4,8,16]:
                seed(s)
                ix=orders[:,:shots].reshape(-1)
                take=torch.arange(len(base['y']),len(base['y'])+len(ix),device=dev)
                d={'w':base['w'],'scale':base['scale'],'texts':base['texts'],
                   'split':{**base['split'],'support':take}}
                for key,extra in [('z',z[ix]),('f',norm(z[ix]@base['w'])),('y',all64['y'][ix].to(dev))]:
                    d[key]=torch.cat([base[key],extra])
                cfg={**c,'shots':shots,'seed':s}
                for mod in [prompt,adapt,ensemble]:mod.run(d,path,cfg,dev,a.assets)
                t=load(path/'teacher.pt',dev)
                ev=d['split']['test']
                for name,logits in t['logits'].items():
                    rows.append(dict(seed=s,shots=shots,model=name,val=t['validation'][name],
                                     accuracy=accuracy(logits[ev],d['y'][ev])))
                print('Done',s,shots,flush=True)
    with (out/'sweep.csv').open('w',newline='',encoding='utf8') as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    jsonout(rows,out/'sweep.json')
if __name__=='__main__':main()

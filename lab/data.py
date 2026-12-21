"""CIFAR binary reader. ID-only train/val/calibration, held-out semantic OOD."""
import tarfile,time
import torch
from torch.nn import functional as F
import numpy as np
from .core import K,NAMES,norm,latency,save,seed
from fetch import verify
from vendor.model import build_model
from vendor.simple_tokenizer import SimpleTokenizer

TEMPLATES=['a photo of a {}.','a blurry photo of a {}.','a small {}.','a close-up photo of a {}.']
NEG=['bicycle','chair','flower','piano','castle','fish','elephant','fruit','tree','building','road','mountain','river','kitchen','computer','train','snake','insect','bridge','human','forest','beach','reptile','house','boat dock','grass','table','mushroom','guitar','field','cloud','wild animal']

def backbone(assets,device):
    f=assets/'ViT-B-32.pt'
    verify(f)
    state=torch.jit.load(str(f),map_location='cpu').state_dict()
    return build_model(state).float().eval().requires_grad_(False).to(device)

def tokens(texts,device):
    enc=SimpleTokenizer()
    ids=[[49406]+enc.encode(t)+[49407] for t in texts]
    return torch.tensor([v+[0]*(77-len(v)) for v in ids],device=device)

def pixels(x):
    a=F.interpolate(x.float()/255,(224,224),mode='bicubic',align_corners=False,antialias=True).clamp(0,1)
    mu=a.new_tensor([.48145466,.4578275,.40821073])[None,:,None,None]
    sd=a.new_tensor([.26862954,.26130258,.27577711])[None,:,None,None]
    return (a-mu)/sd

def sample(assets,c):
    path=assets/'cifar10.tar.gz'
    verify(path)
    with tarfile.open(path,'r:gz') as tf:
        def read(name):
            b=tf.extractfile('cifar-10-batches-bin/'+name+'.bin').read()
            return np.frombuffer(b,dtype=np.uint8).reshape(10000,3073)
        train=np.vstack([read('data_batch_'+str(i)) for i in range(1,6)])
        test=read('test_batch')
    ids=np.array([0,1,2,3,5,9,4,6,7,8])
    rng=np.random.default_rng(c['seed'])
    parts={'support':[],'val':[],'cal':[],'pool':[],'test':[],'ood':[]}
    for j,y in enumerate(ids):
        if j<K:
            order=rng.permutation(np.where(train[:,0]==y)[0])
            # Reserve a fixed 64-shot prefix so every sweep shares exactly the same evaluation set.
            parts['support'].extend(order[:c['shots']])
            start=64
            for name in ['val','cal','pool']:
                end=start+c[name]
                parts[name].extend(order[start:end]);start=end
        parts['test' if j<K else 'ood'].extend(rng.permutation(np.where(test[:,0]==y)[0])[:c['test']]+50000)
    rows=[]; groups={}
    for key,idx in parts.items():
        groups[key]=torch.arange(len(rows),len(rows)+len(idx))
        rows.extend(idx)
    assert len(set(rows))==len(rows)
    a=np.vstack((train,test))[rows]
    targets=torch.tensor(np.argsort(ids)[a[:,0]],dtype=torch.long)
    # Class-balanced unlabeled pool, shuffled before distillation. Suppress labels.
    targets[groups['pool']]=-1
    return dict(x=torch.from_numpy(a[:,1:].copy()).reshape(-1,3,32,32),y=targets,
                rows=torch.tensor(rows),split=groups)

@torch.no_grad()
def prepare(assets,out,c,device):
    seed(c['seed'])
    d=sample(assets,c)
    net=backbone(assets,device)
    v=net.visual
    parts=[]
    def capture(module,inputs,value):parts.append(value.detach().cpu())
    start=time.perf_counter()
    hook=v.ln_post.register_forward_hook(capture)
    for j,b in enumerate(d['x'].split(c['batch'])):
        v(pixels(b.to(device)))
        if j%10==0:print('CLIP batch',j+1,'/',(len(d['x'])+c['batch']-1)//c['batch'],flush=True)
    hook.remove()
    z=torch.cat(parts)
    proj=v.proj.detach().cpu()
    prompts=[t.format(n) for t in TEMPLATES for n in NAMES[:K]]
    texts=norm(net.encode_text(tokens(prompts,device))).view(len(TEMPLATES),K,-1).cpu()
    neg=norm(net.encode_text(tokens([TEMPLATES[0].format(n) for n in NEG],device))).cpu()
    one=d['x'][:1].to(device)
    assert torch.allclose(norm(v(pixels(one))).cpu(),norm(z[:1]@proj),atol=1e-4)
    d.update(z=z,w=proj,f=norm(z@proj),texts=texts,neg=neg,scale=net.logit_scale.exp().item(),
             params=sum(p.numel() for p in v.parameters()),latency=latency(lambda:v(pixels(one)),device,10),
             seconds=time.perf_counter()-start)
    save(d,out/'features.pt')
    print('Feature bank',len(z),'images',d['seconds'],'seconds')

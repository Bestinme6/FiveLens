"""Inference on a local RGB picture. End-to-end routing uses the cached training checkpoints."""
import argparse,json
from pathlib import Path
import torch,numpy as np
from PIL import Image,ImageOps
from lab.core import CN,load,norm
from lab.distill import restore
from lab.reject import scores
from lab.routing import threshold

def read_image(path):
    with Image.open(path) as im:
        if im.width*im.height>24000000:raise ValueError('Image too large')
        rgb=ImageOps.exif_transpose(im).convert('RGB').resize((32,32),Image.Resampling.BICUBIC)
        return torch.from_numpy(np.array(rgb)).permute(2,0,1).unsqueeze(0)

class Engine:
    def __init__(self,out,assets,model='AT'):
        self.out=out;self.assets=assets;self.model=model
        self.net=restore(load(out/('pocket.pt' if model=='KD' else 'hardened.pt')))
        self.gate=load(out/'gate.pt')
        self.visual=None
    @torch.no_grad()
    def teacher(self,x):
        from lab.data import backbone,pixels
        from lab.adapt import Adapter,LoRA,cache_logits
        out=self.out
        if self.visual is None:
            self.visual=backbone(self.assets,'cpu').visual
            self.t=load(out/'teacher.pt')
            self.p=load(out/'prompt.pt')
            self.a=load(out/'adapt.pt')
            self.d=load(out/'features.pt')
            self.cfg=json.loads((out/'manifest.json').read_text())['config']
        v=self.visual;t=self.t;d=self.d;c=self.cfg
        buf=[]
        hook=v.ln_post.register_forward_hook(lambda m,i,o:buf.append(o))
        try:f=norm(v(pixels(x)))
        finally:hook.remove()
        z=buf[0];branch=t['visual'];a=self.a[branch]
        text=d['texts'][0].T*d['scale']
        if branch=='Tip':
            ix=d['split']['support']
            emb=f
            other=f@text+a['alpha']*cache_logits(f,d['f'][ix],d['y'][ix],a['beta'])
        else:
            net=Adapter(f.size(1),c['bottleneck'],c['blend']) if branch=='Adapter' else LoRA(d['w'],c['rank'],c['alpha'])
            net.load_state_dict(a['state']);net.eval()
            emb=net(f if branch=='Adapter' else z)
            other=emb@text
        w=t['weight']
        logits=w*(d['scale']*f@self.p['weights'][t['prompt']].T)+(1-w)*other
        feat=norm(w*f+(1-w)*emb)
        return logits,scores(feat,t['anchors'],self.gate['neg'],logits)
    @torch.no_grad()
    def predict(self,x,rule='MCM',fraction=None):
        logits,z=self.net(x.float()/255)
        score=scores(z,self.net.anchors,self.gate['neg'],logits)
        route=self.model
        edge_conf=float(score['MSP'].item())
        cut=self.gate['thresholds'][route][rule]
        if fraction is not None:
            d=load(self.out/'features.pt');g=load(self.out/'reject.pt')
            dispatch=threshold(g[route]['MSP']['scores'][d['split']['cal']],fraction)
            if edge_conf>=dispatch:
                rule='MSP';cut=dispatch
            else:
                route='Teacher';rule='MCM'
                logits,score=self.teacher(x)
                cut=g[route][rule]['threshold']
        value=float(score[rule].item());label=CN[logits.argmax(1).item()]
        return dict(route=route,closed_class=label,rule=rule,score=value,threshold=cut,
                    decision=label if value>=cut else '拒识，建议复核',edge_confidence=edge_conf,
                    distribution=dict(zip(CN[:6],logits.softmax(1)[0].tolist())))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('image',type=Path)
    p.add_argument('--out',type=Path,default=Path('runs/classroom'))
    p.add_argument('--assets',type=Path,default=Path('assets'))
    p.add_argument('--model',choices=['KD','AT'],default='AT')
    p.add_argument('--rule',choices=['MCM','MSP','Negative'],default='MCM')
    p.add_argument('--cascade',type=float,choices=[0,.1,.25,.5,.75])
    a=p.parse_args()
    torch.set_num_threads(4)
    engine=Engine(a.out,a.assets,a.model)
    print(json.dumps(engine.predict(read_image(a.image),a.rule,a.cascade),ensure_ascii=False,indent=2))

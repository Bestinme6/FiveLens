"""A: three independent vision-side alternatives. LoRA is on CLIP's final projection."""
import torch,math,time,copy
from torch import nn
import torch.nn.functional as F
from .core import norm,accuracy,save,count,K,seed

class Adapter(nn.Module):
    def __init__(self,d,h,blend):
        super().__init__();self.blend=blend
        self.mlp=nn.Sequential(nn.Linear(d,h,bias=False),nn.ReLU(),nn.Linear(h,d,bias=False))
    def forward(self,x):
        return norm((1-self.blend)*x+self.blend*self.mlp(x))

class LoRA(nn.Module):
    def __init__(self,w,r,alpha):
        super().__init__()
        self.register_buffer('w',w,persistent=False)
        self.A=nn.Parameter(torch.randn(r,w.shape[0],device=w.device)*.01)
        self.B=nn.Parameter(w.new_zeros((w.shape[1],r)))
        self.scale=alpha/r
    def forward(self,z):
        return norm(z@self.w+self.scale*(z@self.A.T)@self.B.T)
    def merged(self):
        return self.w+self.scale*(self.B@self.A).T

def cache_logits(q,keys,labels,beta):
    affinity=(beta*(q@keys.T-1)).exp()
    return affinity@F.one_hot(labels,K).float()

def run(d,out,c,device,assets):
    tr,va=[d['split'][k] for k in ['support','val']]
    f=d['f'];y=d['y'];w=d['texts'][0].T*d['scale']
    data={}
    for name in ['Adapter','LoRA']:
        seed(c['seed']+101)
        if name=='Adapter':net=Adapter(f.shape[1],c['bottleneck'],c['blend']).to(device);x=f;lr=.002
        else:net=LoRA(d['w'],c['rank'],c['alpha']);x=d['z'];lr=.001
        opt=torch.optim.AdamW(net.parameters(),lr=lr)
        best=-1;curve=[];start=time.perf_counter()
        for step in range(1,c['steps']+1):
            loss=F.cross_entropy(net(x[tr])@w,y[tr])
            opt.zero_grad();loss.backward();opt.step()
            with torch.no_grad():
                score=accuracy(net(x[va])@w,y[va])
                curve.append([step,loss.item(),score])
                if score>best:
                    state=copy.deepcopy(net.state_dict());best=score;chosen=step
        net.load_state_dict(state)
        with torch.no_grad():
            emb=net(x)
            data[name]=dict(state=state,params=count(net),step=chosen,history=curve,
                logits=emb@w,emb=emb,seconds=time.perf_counter()-start)
            if name=='LoRA':
                err=(emb-norm(x@net.merged())).abs().max().item()
                assert err<1e-4
                data[name]['merge_error']=err
    keys=f[tr];labels=y[tr]
    trials=[]
    start=time.perf_counter()
    for beta in [1.,2.,5.,10.,20.]:
        sim=cache_logits(f[va],keys,labels,beta)
        for alpha in [.5,1.,2.,4.,8.,16.]:
            trials.append([accuracy(f[va]@w+alpha*sim,y[va]),alpha,beta])
    score,alpha,beta=max(trials,key=lambda r:r[0])
    data['Tip']=dict(params=0,emb=f,logits=f@w+alpha*cache_logits(f,keys,labels,beta),
        alpha=alpha,beta=beta,trials=trials,cache_bytes=keys.numel()*keys.element_size()+labels.numel()*labels.element_size(),
        seconds=time.perf_counter()-start)
    save(data,out/'adapt.pt')
    print('Cache validation',score,alpha,beta)

import torch,numpy as np
from .core import K

def metrics(logits,target):
    pred=logits.argmax(-1)
    ok=pred==target
    acc=ok.float().mean().item()
    mat=torch.bincount(K*target+pred,minlength=K*K).reshape(K,K)
    f1=(2*mat.diag()/(mat.sum(0)+mat.sum(1)).clamp_min(1)).mean().item()
    conf=logits.softmax(-1).amax(-1)
    ece=0.
    for k in range(10):
        b=(conf>k/10)&(conf<=(k+1)/10)
        if b.any():ece+=float(b.float().mean()*(conf[b].mean()-ok[b].float().mean()).abs())
    # 95% Wilson interval for an individual accuracy, not run-to-run variability.
    n=len(ok);q=1.959964
    center=(acc+q*q/(2*n))/(1+q*q/n)
    delta=q*(acc*(1-acc)/n+q*q/(4*n*n))**.5/(1+q*q/n)
    return dict(acc=acc,f1=f1,ece=ece,interval=[max(0.,center-delta),min(1.,center+delta)],matrix=mat.tolist())

def paired(a,b,y):
    delta=((a.argmax(1)==y).float()-(b.argmax(1)==y).float()).cpu().numpy()
    idx=np.random.default_rng(42).integers(0,len(y),size=(3000,len(y)))
    return [float(delta.mean()),*np.quantile(delta[idx].mean(1),[.025,.975]).tolist()]

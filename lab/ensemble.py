"""Bridge. Validation selects a prompt branch and a feature branch independently."""
from .core import load,accuracy,norm,save
import torch
def run(d,out,c,device,assets):
    lead=load(out/'prompt.pt',device);a=load(out/'adapt.pt',device)
    logits={name:d['scale']*d['f']@v.T for name,v in lead['weights'].items()}
    logits.update({name:v['logits'] for name,v in a.items()})
    val=d['split']['val']
    def acc(x):return accuracy(x[val],d['y'][val])
    prompt=max(lead['weights'],key=lambda k:acc(logits[k]))
    visual=max(a,key=lambda k:acc(logits[k]))
    # Do not optimize fusion ratios on test data. Keep both branches present.
    weight=max([.5,.25,.75],key=lambda t:acc(t*logits[prompt]+(1-t)*logits[visual]))
    logits['Teacher']=weight*logits[prompt]+(1-weight)*logits[visual]
    emb=norm(weight*d['f']+(1-weight)*a[visual]['emb'])
    save(dict(logits=logits,features=emb,prompt=prompt,visual=visual,weight=weight,
              anchors=norm(weight*lead['weights'][prompt]+(1-weight)*d['texts'][0]),
              validation={k:acc(x) for k,x in logits.items()}),out/'teacher.pt')
    print(prompt,visual,weight,acc(logits['Teacher']))

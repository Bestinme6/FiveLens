"""Edge/teacher routing and post-attack selective risk, shared by C and D."""
from .core import load
from .reject import scores
import torch

def threshold(cal,fraction):
    if fraction==0:return 2.0
    return float(cal.sort(descending=True).values[max(0,round(fraction*len(cal))-1)])

def evaluate(d,r,t,g):
    test,ood,cal=[d['split'][k] for k in ['test','ood','cal']]
    y=d['y'][test];tp=t['logits']['Teacher'].argmax(1)
    teacher=g['Teacher']['MCM']
    accept=teacher['scores']>=teacher['threshold']
    rows=[];stress=[]
    for name in ['KD','AT']:
        model=r[name]
        conf=g[name]['MSP']['scores']
        edge=model['logits'].argmax(1)
        for f in [0,.1,.25,.5,.75]:
            cut=threshold(conf[cal],f)
            direct=conf>=cut
            ok=direct|accept
            pred=torch.where(direct,edge,tp)
            correct=(pred[test]==y)&ok[test]
            rows.append(dict(model=name,target=f,cutoff=cut,
                edge_rate=direct[torch.cat([test,ood])].float().mean().item(),
                coverage=ok[test].float().mean().item(),correct_id=correct.float().mean().item(),
                false_accept=ok[ood].float().mean().item(),
                overall=(correct.sum()+(~ok[ood]).sum()).item()/(len(test)+len(ood))))
        for attack,record in model['attacks'].items():
            pred=record['logits'].argmax(1)
            score=scores(record['features'],t['anchors'],d['neg'],record['logits'])
            for rule,values in score.items():
                ok=values>=g[name][rule]['threshold']
                stress.append(dict(model=name,attack=attack,rule=rule,
                     coverage=ok.float().mean().item(),wrong_accepted=((pred!=y)&ok).float().mean().item(),
                     correct_accepted=((pred==y)&ok).float().mean().item()))
    return rows,stress

"""D: open-set risk. Larger scores indicate ID. Calibration never reads OOD examples."""
import math,torch
from .core import load,save

def scores(z,anchors,negative,logits):
    pos=z@anchors.T
    neg=z@negative.T
    def evidence(x):return torch.logsumexp(x/.03,dim=-1)-math.log(x.shape[-1])
    return dict(MCM=pos.softmax(1).amax(1),MSP=logits.softmax(1).amax(1),
                Negative=(evidence(pos)-evidence(neg)).sigmoid())

def cutoff(cal,retain):
    idx=len(cal)-math.ceil(len(cal)*retain)
    return cal.sort().values[idx].item()

def roc(known,unknown):
    # Include every tied score in one step; ID is the positive population.
    v=torch.cat([known,unknown])
    labels=torch.cat([torch.ones_like(known),torch.zeros_like(unknown)])
    values,order=v.sort(descending=True)
    ends=torch.cat([values[1:]!=values[:-1],values.new_ones(1).bool()])
    def rate(x):
        return torch.cat([v.new_zeros(1),x.cumsum(0)[ends]/x.sum()])
    tpr=rate(labels[order]);fpr=rate(1-labels[order])
    return dict(auroc=torch.trapz(tpr,fpr).item(),fpr95=fpr[tpr>=.95][0].item(),
                curve=torch.stack([fpr,tpr],1).cpu().tolist())

def run(d,out,c,device,assets):
    t=load(out/'teacher.pt',device)
    r=load(out/'robust.pt',device)
    known,unknown,cal=[d['split'][k] for k in ['test','ood','cal']]
    res={}
    for model,z,anchors,logits in [
       ('Zero',d['f'],d['texts'][0],t['logits']['Zero']),
       ('Teacher',t['features'],t['anchors'],t['logits']['Teacher']),
       *[(n,r[n]['features'],t['anchors'],r[n]['logits']) for n in ['KD','AT']]]:
        res[model]={}
        for name,s in scores(z,anchors,d['neg'],logits).items():
            row=roc(s[known],s[unknown])
            threshold=cutoff(s[cal],c['retain'])
            accept=s>=threshold
            ok=logits[known].argmax(1)==d['y'][known]
            row.update(threshold=threshold,coverage=accept[known].float().mean().item(),
                       false_accept=accept[unknown].float().mean().item(),
                       correct_accept=(accept[known]&ok).float().mean().item(),
                       accepted_acc=ok[accept[known]].float().mean().item() if accept[known].any() else None,
                       scores=s)
            res[model][name]=row
        print(model,{k:round(v['auroc'],3) for k,v in res[model].items()})
    save(res,out/'reject.pt')
    save(dict(neg=d['neg'],thresholds={n:{k:v['threshold'] for k,v in res[n].items()} for n in ['KD','AT']}),out/'gate.pt')

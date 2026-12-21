"""Export a self-contained classroom lab and machine-readable evaluations."""
from pathlib import Path
import base64,io,json,csv
import torch
import numpy as np
from PIL import Image
from .core import K,CN,load,jsonout
from .metrics import metrics,paired

def picture(x):
    buf=io.BytesIO()
    Image.fromarray(x.permute(1,2,0).cpu().numpy()).save(buf,format='PNG')
    return 'data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode('ascii')

def output_csv(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def run(d,out,c,device,assets):
    p,a,t,b,r,g=[load(out/(n+'.pt'),device) for n in ['prompt','adapt','teacher','student','robust','reject']]
    test=d['split']['test'];y=d['y'][test]
    idx=torch.cat([test,d['split']['ood']])
    logits={**t['logits'],**{n:v['logits'] for n,v in b.items()},'AT':r['AT']['logits']}
    val=d['split']['val']
    base={n:metrics(x[test],y) for n,x in logits.items()}
    for name,row in base.items():
        row['val']=metrics(logits[name][val],d['y'][val])['acc']
        row['params']=p['params'] if name=='CoOp' else a[name]['params'] if name in a else b['CE']['params'] if name in [*b,'AT'] else None if name=='Teacher' else 0
    attack={}
    for n in ['KD','AT']:
        clean=r[n]['logits'][test].argmax(1)==y
        attack[n]={}
        for k,v in r[n]['attacks'].items():
            corr=v['logits'].argmax(1)==y
            attack[n][k]=dict(acc=corr.float().mean().item(),both=(clean&corr).float().mean().item(),
                              drop=(clean&~corr).sum().item()/max(1,clean.sum().item()),linf=v['max_delta'])
    gates={n:{m:{k:v for k,v in row.items() if k!='scores'} for m,row in rules.items()} for n,rules in g.items()}
    pairs={n+' vs '+m:paired(logits[n][test],logits[m][test],y) for n,m in [('Teacher','Zero'),('KD','CE'),('KD','Hard'),('KD','KL'),('AT','KD')]}
    results=dict(c=c,classes=CN,models=base,attacks=attack,gates=gates,pairs=pairs,
        fusion=[t['prompt'],t['visual'],t['weight']],visual_params=d['params'],tip_bytes=a['Tip']['cache_bytes'],
        lora_error=a['LoRA']['merge_error'],clip_ms=d['latency'],pocket_ms=b['KD']['latency'],
        best_steps={'CoOp':p['step'],**{k:a[k]['step'] for k in ['Adapter','LoRA']}},
        hardware=json.loads((out/'manifest.json').read_text())['done'],
        history={**{n:v['history'] for n,v in b.items()},'CoOp':p['history'],'LoRA':a['LoRA']['history'],
                 'Adapter':a['Adapter']['history'],'AT':r['history']})
    from .routing import evaluate
    results['routing'],results['stress']=evaluate(d,r,t,g)
    output_csv(out/'cascade.csv',results['routing'])
    output_csv(out/'stress_gate.csv',results['stress'])
    if (out/'sweep.json').exists():results['sweep']=json.loads((out/'sweep.json').read_text())
    if (out/'shift.csv').exists():
        with (out/'shift.csv').open(encoding='utf-8-sig') as fp:
            results['shift']=list(csv.DictReader(fp))
    demo=out/'examples'
    demo.mkdir(exist_ok=True)
    for first in idx[::c['test']]:
        Image.fromarray(d['x'][first].permute(1,2,0).cpu().numpy()).save(demo/(str(int(d['rows'][first])-50000)+'.png'))
    output_csv(out/'metrics.csv',[dict(model=k,**{a:v[a] for a in ['params','val','acc','f1','ece']}) for k,v in base.items()])
    output_csv(out/'open_set.csv',[dict(model=k,rule=m,**{j:w for j,w in row.items() if j!='curve'}) for k,v in gates.items() for m,row in v.items()])
    output_csv(out/'robustness.csv',[dict(model=k,attack=m,**row) for k,v in attack.items() for m,row in v.items()])
    trace=[];examples=[];pred={n:x[idx].argmax(1).tolist() for n,x in logits.items()}
    for j,i in enumerate(idx.tolist()):
        truth=int(d['y'][i]); row=int(d['rows'][i])-50000
        labels={n:v[j] for n,v in pred.items()}
        scores={n:{m:float(v['scores'][i]) for m,v in rules.items()} for n,rules in g.items()}
        trace.append(dict(cifar_test_id=row,truth=CN[truth],group='ID' if truth<K else 'OOD',
            **{n:CN[k] for n,k in labels.items()},**{n+'_'+m:v for n,w in scores.items() for m,v in w.items()}))
        item=dict(i=row,y=truth,p=labels,s=scores,img=picture(d['x'][i]))
        if truth<K:
            item['adv']={}
            for n in ['KD','AT']:
                adv=r[n]['example'][j]
                diff=(adv-d['x'][i].float()/255)*8+.5
                item['adv'][n]=[picture((adv*255).round().byte()),picture((diff.clamp(0,1)*255).byte()),
                      r[n]['attacks']['PGD'+str(max(c['eps']))]['logits'][j].argmax().item()]
        examples.append(item)
    output_csv(out/'samples.csv',trace)
    jsonout(results,out/'results.json')
    results['examples']=examples
    html=Path(__file__).with_name('template.html').read_text(encoding='utf8')
    (out/'index.html').write_text(html.replace('__DATA__',json.dumps(results,ensure_ascii=False,allow_nan=False).replace('</','<\\/')),encoding='utf8')
    print('Report:',out/'index.html')

"""Leader: natural-language ensemble and differentiable CoOp, fixed image encoder."""
import torch,time
from torch import nn
import torch.nn.functional as F
from .core import K,NAMES,norm,accuracy,save
from .data import tokens,backbone,TEMPLATES

class SoftPrompt(nn.Module):
    def __init__(self,model,device):
        super().__init__()
        self.model=model
        ids=tokens([TEMPLATES[0].format(n) for n in NAMES[:K]],device)
        self.ends=ids.argmax(-1)
        length=int(self.ends.max())+1
        self.emb=model.token_embedding(ids[:,:length]).detach()
        # Causal CLIP attention means positions after EOT cannot affect its representation.
        for block in model.transformer.resblocks:
            block.attn_mask=block.attn_mask[:length,:length]
        self.ctx=nn.Parameter(self.emb[0,1:5].clone())
    def forward(self):
        m=self.model
        x=torch.cat([self.emb[:,:1],self.ctx[None].expand(K,-1,-1),self.emb[:,5:]],dim=1)
        h=m.transformer((x+m.positional_embedding[:x.shape[1]]).transpose(0,1)).transpose(0,1)
        z=m.ln_final(h)[torch.arange(K,device=x.device),self.ends]
        return norm(z@m.text_projection)

def run(d,out,c,device,assets):
    start=time.perf_counter()
    p=SoftPrompt(backbone(assets,device),device)
    assert torch.allclose(p(),d['texts'][0],atol=1e-4)
    base=d['f']*d['scale']
    tr,val=[d['split'][k] for k in ['support','val']]
    opt=torch.optim.SGD([p.ctx],lr=.002,momentum=.9)
    history=[];best=-1
    for step in range(c['prompt_steps']+1):
        w=p()
        l=F.cross_entropy(base[tr]@w.T,d['y'][tr])
        score=accuracy(base[val]@w.detach().T,d['y'][val])
        history.append([step,l.item(),score])
        if step and score>best:
            best=score;ctx=p.ctx.detach().clone();weight=w.detach();chosen=step
        if step==c['prompt_steps']:break
        opt.zero_grad();l.backward();nn.utils.clip_grad_norm_([p.ctx],2.0);opt.step()
    heads={'Zero':d['texts'][0],'Templates':norm(d['texts'].mean(0)),'CoOp':weight}
    save(dict(weights=heads,ctx=ctx,history=history,step=chosen,params=ctx.numel(),
              seconds=time.perf_counter()-start),out/'prompt.pt')
    print('CoOp validation',best,'step',chosen)

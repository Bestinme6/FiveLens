"""One protocol for all five work packages."""
from pathlib import Path
import json, random, time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

NAMES=['airplane','automobile','bird','cat','dog','truck','deer','frog','horse','ship']
CN=['飞机','汽车','鸟','猫','狗','卡车','鹿','青蛙','马','船']
K=6
def seed(n):
    random.seed(n); np.random.seed(n); torch.manual_seed(n)

def norm(x):
    return F.normalize(x,dim=-1)

def accuracy(logits,y):
    return (logits.argmax(1)==y).float().mean().item()

def count(net):
    return sum(p.numel() for p in net.parameters() if p.requires_grad)

def load(path,device='cpu'):
    return torch.load(path,map_location=device,weights_only=True)

def save(obj,path):
    path=Path(path)
    tmp=path.with_suffix('.tmp')
    torch.save(obj,tmp)
    tmp.replace(path)

def jsonout(data,path):
    Path(path).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')

def sync(device):
    if str(device).startswith('cuda'):torch.cuda.synchronize()

def latency(fn,device,reps=20):
    with torch.no_grad():
        for _ in range(3):fn()
        times=[]
        for _ in range(reps):
            sync(device); t=time.perf_counter()
            fn(); sync(device);times.append(1000*(time.perf_counter()-t))
    return float(np.median(times))

"""Download public weights & CIFAR binary in resumable chunks. Only load verified files."""
import hashlib, concurrent.futures, subprocess, os, time
from pathlib import Path

ASSETS={
 'ViT-B-32.pt':('https://openaipublic.blob.core.windows.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt',353976522,'40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af'),
 'cifar10.tar.gz':('https://cave.cs.toronto.edu/kriz/cifar-10-binary.tar.gz',170052171,'c32a1d4ab5d03f1284b67883e8d87530')}
def verify(path):
    _,size,expected=ASSETS[path.name]
    h=hashlib.sha256() if len(expected)==64 else hashlib.md5()
    with path.open('rb') as fp:
        for b in iter(lambda:fp.read(1024*1024),b''):h.update(b)
    if path.stat().st_size!=size or h.hexdigest()!=expected:
        raise ValueError(f'{path} 文件损坏，请移走该文件及对应 parts 目录，重新下载')

def fetch(root):
    root.mkdir(parents=True,exist_ok=True)
    for name,(url,n,_) in ASSETS.items():
        path=root/name
        if path.exists():
            verify(path)
            continue
        pieces=root/(name+'.parts')
        pieces.mkdir(exist_ok=True)
        step=4*1024**2
        def get(start):
            end=min(n,start+step)-1
            file=pieces/str(start)
            for retry in range(5):
                if file.is_file() and file.stat().st_size==end-start+1:return file
                subprocess.run(['curl.exe' if os.name=='nt' else 'curl','-fsSL','--connect-timeout','15','--max-time','90','--range',f'{start}-{end}',url,'-o',str(file)])
                if file.is_file() and file.stat().st_size==end-start+1:return file
                time.sleep(2+retry)
            raise RuntimeError(f'重试下载 {name} 分片 {start}')
        with concurrent.futures.ThreadPoolExecutor(6) as pool:
            parts=list(pool.map(get,range(0,n,step)))
        with path.open('wb') as fp:
            for part in parts:fp.write(part.read_bytes())
        verify(path)
        print('OK',name,flush=True)
        for part in parts:part.unlink()
        pieces.rmdir()
if __name__=='__main__':
    import sys
    fetch(Path(sys.argv[1] if len(sys.argv)>1 else 'assets'))

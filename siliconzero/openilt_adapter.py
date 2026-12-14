"""Opt-in OpenILT adapter for a trusted local checkout and its kernel assets.
No simulator fallback: external failures propagate. Run only code you trust.
"""
import argparse, hashlib, json, os, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
if __package__ in (None, ""):
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from siliconzero.benchmetrics import binary, lithography_metrics

def _sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def run_openilt(root, mask, target, *, pixel_nm, config='config/lithosimple.txt', timeout=180, upstream_epe=False):
    root=Path(root).resolve(); cfg=(root/config).resolve(); m,t=binary(mask),binary(target)
    if m.shape!=t.shape: raise ValueError('Mask and target shape mismatch')
    # Native kernel has a finite support; no resizing or implicit physical scale.
    if not cfg.is_relative_to(root) or not cfg.is_file() or not (root/'pylitho/exact.py').is_file(): raise FileNotFoundError('OpenILT checkout/config missing')
    with tempfile.TemporaryDirectory() as folder:
        folder=Path(folder); inp=folder/'input.npz'; out=folder/'output.npz'; meta=folder/'metadata.json'
        np.savez(inp,mask=m,target=t)
        args=[sys.executable,str(Path(__file__).resolve()),'--worker',str(root),str(cfg),str(inp),str(out),str(meta)]
        if upstream_epe: args.append('--upstream-epe')
        p=subprocess.run(args,cwd=root,env={**os.environ,'CUDA_VISIBLE_DEVICES':''},capture_output=True,text=True,timeout=timeout)
        if p.returncode: raise RuntimeError(f'OpenILT failed ({p.returncode}): {p.stderr[-4000:]}')
        with np.load(out,allow_pickle=False) as z:
            arrays={k:z[k] for k in ('nominal','maximum','minimum')}
        md=json.loads(meta.read_text())
    for a in arrays.values():
        if a.shape!=m.shape or not np.isfinite(a).all() or np.any((a<0)|(a>1)): raise ValueError('Unexpected OpenILT output')
    b={k:a>=.5 for k,a in arrays.items()}
    result=lithography_metrics(t,b['nominal'],pixel_nm=pixel_nm,extremes=(b['maximum'],b['minimum']))
    return {'backend':'OpenILT exact.LithoSim','provenance':md,'metrics':result,'arrays':arrays}

def worker(root,cfg,inp,out,meta,upstream_epe):
    # Deliberately imports from trusted checkout inside separate process.
    sys.path.insert(0,str(root))
    import torch
    from pylitho.exact import LithoSim
    model=LithoSim(str(cfg)); kdir=(root/str(model._config['KernelDir'])).resolve()
    if not kdir.is_dir(): raise FileNotFoundError('Kernel directory missing')
    with np.load(inp,allow_pickle=False) as z:
        m=torch.tensor(z['mask'],dtype=torch.float32); t=torch.tensor(z['target'],dtype=torch.float32)
    with torch.no_grad(): outputs=model(m)
    arrays={k:a.detach().cpu().numpy() for k,a in zip(('nominal','maximum','minimum'),outputs,strict=True)}
    md={'config':str(cfg.relative_to(root)),'config_sha256':_sha(cfg),'exact_sha256':_sha(root/'pylitho/exact.py'),'kernel_files':{str(p.relative_to(kdir)):_sha(p) for p in sorted(kdir.rglob('*.pt'))},'torch':torch.__version__,'threshold':.5,'device':'cpu','shape':list(m.shape)}
    rev=subprocess.run(['git','rev-parse','HEAD'],cwd=root,capture_output=True,text=True); md['git_commit']=rev.stdout.strip() if rev.returncode==0 else None
    status=subprocess.run(['git','status','--porcelain'],cwd=root,capture_output=True,text=True); md['git_dirty']=bool(status.stdout.strip()) if status.returncode==0 else None
    if upstream_epe:
        from pyilt.evaluation import EPEChecker
        inner,outer=EPEChecker(model,.5,device=torch.device('cpu')).run(m.clone(),t.clone(),scale=1)
        md['upstream_epe']={'inner':int(inner),'outer':int(outer),'total':int(inner+outer),'note':'Native OpenILT pixel-coordinate probe protocol; use native physical sampling.'}
    np.savez(out,**arrays); meta.write_text(json.dumps(md))

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--worker',nargs=5,type=Path,required=True); p.add_argument('--upstream-epe',action='store_true'); a=p.parse_args(); worker(*a.worker,a.upstream_epe)

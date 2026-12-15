"""Stable 1.0 research facade and local content-addressed experiment registry."""
from pathlib import Path
from importlib.util import find_spec
import hashlib,json,platform,subprocess,sys,tempfile
import numpy as np
from . import __version__
from .continuous import Trial,Setpoints
from .stochastic import NoiseConfig
from .contracts import ProcessConfig
from .optics import ImagingConfig, abbe
from .stochastic_demo import SETTINGS
from .gds import read_gds
from .geometry import rasterize, Window, LayerKey, LayerSpec
from .verification import Acceptance, topology
from .physics import metrics
from .risk import lower_cvar

REGISTRY_VERSION=1

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()


def safe_path(root,relative):
    root=Path(root).resolve(); p=Path(relative)
    if p.is_absolute() or '..' in p.parts: raise ValueError('Unsafe relative path')
    full=(root/p).resolve()
    if not full.is_relative_to(root): raise ValueError('Path escapes root')
    return full


def registry(root):
    root=Path(root); records=[]
    for folder in sorted(root.glob('mvp[0-9][0-9]')):
        if not folder.is_dir(): continue
        files=[]
        for p in sorted(folder.rglob('*')):
            if p.is_file():
                rel=p.relative_to(root).as_posix(); safe_path(root,rel)
                files.append(dict(path=rel,bytes=p.stat().st_size,sha256=sha(p)))
        records.append(dict(id=folder.name,source='local synthetic/analytical research; no external physical validation',files=files))
    # Initial pre-directory artifacts remain in archive and are covered by archive integrity.
    return dict(schema=REGISTRY_VERSION,release=__version__,records=records)


def verify_registry(root,reg):
    root=Path(root).resolve()
    if reg.get('schema')!=REGISTRY_VERSION: raise ValueError('Unknown registry schema')
    errors=[]; seen=set(); ids=set(); count=0
    for r in reg['records']:
        if r['id'] in ids: raise ValueError('Duplicate record')
        ids.add(r['id'])
        for f in r['files']:
            rel=f['path']; p=safe_path(root,rel)
            if rel in seen or Path(rel).parts[0]!=r['id']: raise ValueError('Duplicate or misplaced file')
            seen.add(rel); count+=1
            if not p.is_file(): errors.append(dict(path=rel,error='missing'))
            elif p.stat().st_size!=f['bytes'] or sha(p)!=f['sha256']: errors.append(dict(path=rel,error='hash or size mismatch'))
    # Reject newly inserted files in a registered experiment folder.
    for rid in ids:
        for p in safe_path(root,rid).rglob('*'):
            if p.is_file() and p.relative_to(Path(root)).as_posix() not in seen: errors.append(dict(path=p.relative_to(Path(root)).as_posix(),error='unregistered'))
    return dict(verified=not errors,files=count,errors=errors)


def simulate(target,mask,*,control=Setpoints(),etch=1,seed=0,noise=NoiseConfig(),config=ProcessConfig(),settings=SETTINGS):
    return Trial(target,mask,seed,noise,config,settings).assess(control,(etch,),arrays=True)[0]


def load_sample(root,sample):
    root=Path(root); rows=json.loads((root/'mvp09/manifest.json').read_text()); row=next((r for r in rows if r['sample']==sample),None)
    if row is None: raise ValueError('Unknown sample')
    with np.load(root/'mvp09/designs.npz',allow_pickle=False) as f: target=f[sample+'_target']; mask=f[sample+'_mask']
    return target,mask,row


def diagnostics():
    from importlib.metadata import version,PackageNotFoundError
    deps={}
    for x in ['numpy','scipy','shapely','Pillow','torch','gymnasium','gdstk','pytest']:
        try: deps[x]=version(x)
        except PackageNotFoundError: deps[x]=None
    return dict(python=platform.python_version(),platform=platform.platform(),dependencies=deps,external_validation=False,note='Installed distributions only; external datasets and kernels require separate verification.')


def replay_legacy(root):
    root=Path(root); expected=root/'mvp09/legacy-replay.json'
    with tempfile.TemporaryDirectory() as t:
        out=Path(t)/'replay.json'; subprocess.run([sys.executable,'-m','siliconzero.experiment','--episodes','2000','--output',str(out)],check=True,stdout=subprocess.DEVNULL)
        return dict(identical=sha(out)==sha(expected),expected_sha256=sha(expected),actual_sha256=sha(out))


def audit_continuous(report, raw_candidates=None):
    rows=report['rows']; errors=[]; groups={}
    for r in rows:
        key=(r['method'],r['regime']); groups.setdefault(key,[]).append(r)
    for (m,g),a in groups.items():
        x=[r['iou'] for r in a]; s=report['summary'][m][g]
        checks=dict(n=len(a),mean_iou=float(np.mean(x)),max_iou=max(x),min_iou=min(x),pooled_cvar10=lower_cvar(x),mean_defects=float(np.mean([r['defects'] for r in a])),topology_free=float(np.mean([r['defects']==0 for r in a])),any_pass=sum(r['any_pass'] for r in a))
        if s!=checks: errors.append(f'{m}/{g}: summary mismatch')
    pairs={}
    for r in rows: pairs.setdefault((r['sample'],r['regime'],r['trial']),{})[r['method']]=r
    for k,v in pairs.items():
        a,b,c=(v[m] for m in ('legacy-hindsight','dose-hindsight','joint-hindsight'))
        if not a['iou']<=b['iou']<=c['iou'] or not int(a['any_pass'])<=int(b['any_pass'])<=int(c['any_pass']): errors.append(f'{k}: nested candidate monotonicity')
    candidate_count=None
    if raw_candidates is not None:
        from .continuous import candidates,select
        from dataclasses import asdict
        l,d,j=candidates(report['controls']['sobol_power'],report['controls']['sobol_seed'])
        expected=[(asdict(c),e) for c in j for e in range(3)]
        seen=set(); candidate_count=0
        for rec in raw_candidates:
            k=(rec['sample'],rec['regime'],rec['trial']); rr=rec['candidates']; candidate_count+=len(rr)
            if k in seen or k not in pairs or len(rr)!=len(expected): errors.append(f'{k}: invalid candidate pairing'); continue
            seen.add(k)
            if [(r['control'],r['etch']) for r in rr]!=expected: errors.append(f'{k}: candidate ordering mismatch')
            if any(r['passed']!=(r['iou']>=.90 and r['defects']==0) for r in rr): errors.append(f'{k}: acceptance mismatch')
            for name,subset in [('legacy-hindsight',rr[:len(l)*3]),('dose-hindsight',rr[:len(d)*3]),('joint-hindsight',rr)]:
                b=select(subset); a=select(subset,'acceptance'); saved=pairs[k][name]
                if rec['seed']!=saved['seed'] or any(saved[field]!=value for field,value in b.items()) or saved['acceptance_choice']!=a or saved['any_pass']!=a['passed']: errors.append(f'{k}/{name}: candidate selection mismatch')
        if seen!=set(pairs): errors.append('Missing candidate scenarios')
        if candidate_count!=report['counts']['diagnostic_recipes']: errors.append('Candidate count mismatch')
    return dict(verified=not errors,scenarios=len(pairs),rows=len(rows),candidate_count=candidate_count,errors=errors)

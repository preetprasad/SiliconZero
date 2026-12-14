"""Strict, manifest-backed ingestion of native LithoBench PNG/GLP layouts.
No implicit resizing, guessed design identities, or silent missing-file drops.
"""
from pathlib import Path
from io import BytesIO
import hashlib, json, math
from collections import defaultdict
import numpy as np

ROLES={'maskopt':('glp','target','pixelILT'), 'simulation':('pixelILT','litho','printed'), 'soft_simulation':('pixelILT','litho','resist')}
IMAGE_ROLES={'target','pixelILT','litho','printed','resist'}

def digest(data): return hashlib.sha256(data).hexdigest()

def _file(root, rel):
    p=Path(rel)
    if p.is_absolute() or '..' in p.parts: raise ValueError('Unsafe relative path')
    path=(root/p).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file(): raise ValueError(f'Missing or unsafe file: {rel}')
    return path

def _decode(data, role, max_pixels=16_777_216):
    from PIL import Image
    with Image.open(BytesIO(data)) as im:
        if im.format!='PNG' or im.width*im.height>max_pixels: raise ValueError('Expected bounded PNG')
        if im.mode not in ('1','L','RGB'): raise ValueError('Expected 1-bit or 8-bit grayscale/RGB PNG')
        arr=np.asarray(im)
        if arr.ndim==3:
            if not np.all(arr==arr[..., :1]): raise ValueError('Non-grayscale RGB')
            arr=arr[...,0]
        a=arr.astype(np.float32)/(1 if arr.dtype==bool else 255)
    if role in ('target','printed') and not np.all((a==0)|(a==1)): raise ValueError(f'{role} must be binary')
    return a

def build_manifest(root, subset, *, task='maskopt', design_ids=None, source='lithobench-unverified', pixel_nm, expected_hashes=None):
    """root is a subset directory. Optional trusted path->SHA256 map must match exactly.
    design_ids maps sample stems to externally established original design IDs.
    """
    root=Path(root).resolve(); pitch=float(pixel_nm)
    if not math.isfinite(pitch) or pitch<=0 or task not in ROLES or not subset or not source: raise ValueError('Invalid dataset metadata')
    files={}
    for role in ROLES[task]:
        ext='.glp' if role=='glp' else '.png'
        files[role]={p.stem:p.relative_to(root).as_posix() for p in (root/role).glob('*'+ext)}
    ids=set(next(iter(files.values())))
    if not ids or any(set(f)!=ids for f in files.values()): raise ValueError('Missing/unpaired dataset files')
    if design_ids is not None and (set(design_ids)!=ids or any(not isinstance(v,str) or not v.strip() for v in design_ids.values())): raise ValueError('Design mapping must cover all samples')
    samples=[]; hashes={}
    for sid in sorted(ids):
        entries={}; shapes=set(); target_digest=None
        for role in ROLES[task]:
            rel=files[role][sid]; data=_file(root,rel).read_bytes(); h=digest(data); hashes[rel]=h
            entry={'path':rel,'sha256':h,'bytes':len(data)}
            if role in IMAGE_ROLES:
                a=_decode(data,role); entry['shape']=list(a.shape); shapes.add(a.shape)
                if role=='target': target_digest=digest(str(a.shape).encode()+a.tobytes())
            entries[role]=entry
        if len(shapes)!=1: raise ValueError(f'Image shape mismatch: {sid}')
        samples.append({'id':sid,'design_id':None if design_ids is None else design_ids[sid], 'target_digest':target_digest,'files':entries})
    if expected_hashes is not None and hashes!=expected_hashes: raise ValueError('Trusted checksum list mismatch')
    return {'schema':1,'subset':subset,'task':task,'source':source,'pixel_nm':pitch,'integrity':'matched-supplied-checksums' if expected_hashes is not None else 'local-snapshot-only','samples':samples}

class Dataset:
    def __init__(self,root,manifest):
        self.root=Path(root).resolve(); self.manifest=json.loads(json.dumps(manifest)); m=self.manifest
        if m['schema']!=1 or m['task'] not in ROLES or not math.isfinite(m['pixel_nm']) or m['pixel_nm']<=0: raise ValueError('Invalid manifest')
        self.samples={s['id']:s for s in m['samples']}
        if not self.samples or len(self.samples)!=len(m['samples']): raise ValueError('Duplicate/empty sample ids')
        if any(set(s['files'])!=set(ROLES[m['task']]) for s in self.samples.values()): raise ValueError('Invalid file roles')
    def load(self,sid):
        s=self.samples[sid]; result={}; shapes=set()
        for role,entry in s['files'].items():
            data=_file(self.root,entry['path']).read_bytes()
            if len(data)!=entry['bytes'] or digest(data)!=entry['sha256']: raise ValueError('File integrity failure: '+entry['path'])
            if role in IMAGE_ROLES:
                a=_decode(data,role)
                if list(a.shape)!=entry['shape']: raise ValueError('Shape mismatch')
                if role=='target' and digest(str(a.shape).encode()+a.tobytes())!=s['target_digest']: raise ValueError('Target digest mismatch')
                a.setflags(write=False); result[role]=a; shapes.add(a.shape)
            else: result[role]=data
        if len(shapes)!=1: raise ValueError('Image shape mismatch')
        return result
    def verify(self):
        for sid in self.samples: self.load(sid)
        return len(self.samples)

def design_split(manifest, *, seed=42, fractions=(.6,.2,.2)):
    """Group-disjoint deterministic split; fail closed on missing design IDs and
    exact target duplicates attributed to different designs. No near-duplicate claim."""
    f=np.asarray(fractions,float)
    if f.shape!=(3,) or not np.isfinite(f).all() or np.any(f<=0) or not np.isclose(f.sum(),1): raise ValueError('Invalid split fractions')
    groups=defaultdict(list); seen={}
    for s in manifest['samples']:
        g=s['design_id']; h=s['target_digest']
        if not isinstance(g,str) or not g.strip(): raise ValueError('Original design provenance required')
        if h is not None and h in seen and seen[h]!=g: raise ValueError('Exact target duplicate across design IDs')
        if h is not None: seen[h]=g
        groups[g].append(s['id'])
    if len(groups)<3: raise ValueError('At least three design groups required')
    ids=sorted(groups,key=lambda x:(digest(f'{seed}:{x}'.encode()),x)); n=len(ids)
    a=max(1,min(n-2,int(n*f[0]))); b=max(1,min(n-a-1,int(n*f[1])))
    return {k:{'designs':g,'samples':sorted(s for d in g for s in groups[d])} for k,g in zip(('train','validation','test'),(ids[:a],ids[a:a+b],ids[a+b:]))}

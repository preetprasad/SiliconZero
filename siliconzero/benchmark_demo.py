"""Manifest-driven equal-budget benchmark; generated fixtures are NOT LithoBench."""
import argparse, json, hashlib, platform, sys
from pathlib import Path
from itertools import product
import numpy as np
import scipy
from PIL import Image
from . import __version__
from .datasets import build_manifest, Dataset, design_split
from .benchmetrics import lithography_metrics
from .budget import equal_budget
from .contracts import Disturbance
from .optics import ImagingConfig, Illumination
from .physics import Optics, develop
from .inverse import MaskGrid, Objective, InverseProblem

def fixtures(root):
    root=Path(root); mapping={}
    for r in ('glp','target','pixelILT'): (root/r).mkdir(parents=True,exist_ok=True)
    for d in range(10):
        # Each design contributes sibling tiles sharing design-specific line widths,
        # orientation and topology family; offsets differ. No external source.
        for tile in range(2):
            rng=np.random.default_rng(1000+2*d+tile); a=np.zeros((64,64),bool)
            w=5+d%5; shift=int(rng.integers(-2,3)); y=7+tile*2; x=7+shift
            a[y:y+18+d%4,x:x+w]=1; a[y:y+w,x:x+17+d%5]=1
            a[9+d%4:26+tile,30+shift:30+shift+w+2]=1
            a[34:49+d%3,9+tile:9+tile+w+4]=1
            a[34+shift:34+shift+w+2,29:51]=1; a[34+shift:54,51-w:51]=1
            if d%2: a=np.rot90(a)
            if d%3==0: a[26:30,22+tile:26+tile]=1
            sid=f'synthetic_d{d:02d}_t{tile}'; mapping[sid]=f'synthetic-design-{d:02d}'
            Image.fromarray(a.astype(np.uint8)*255).save(root/'target'/f'{sid}.png')
            Image.fromarray(a.astype(np.uint8)*255).save(root/'pixelILT'/f'{sid}.png')
            # Opaque placeholder; ingestion verifies bytes only, never parses GLP.
            (root/'glp'/f'{sid}.glp').write_text(f'SYNTHETIC FORMAT FIXTURE ONLY; NOT VALID GLP: {sid}\n')
    return mapping

def evaluate(problem,p):
    mask=problem.grid.binary(p); images=problem.intensities(problem.grid.initial(mask)); prints=[develop(images[c.focus_nm],problem.dose*c.dose_multiplier,problem.optics) for c in problem.corners]
    n=next(i for i,c in enumerate(problem.corners) if c.focus_nm==0 and c.dose_multiplier==1)
    out=lithography_metrics(problem.target,prints[n],pixel_nm=problem.optics.pixel_nm,corners=prints,tolerance_nm=15)
    ev=problem.evaluate(p)
    out.update(mean_iou=ev['mean_iou'],worst_iou=ev['worst_iou'],passing_corners=ev['passing_corners'],total_corners=len(prints),mask_audit=ev['mask_audit'],corner_results=ev['corners'])
    return out,mask

def run(dataset,split,budget=40,seeds=(42,43),partition='test'):
    dataset.verify(); m=dataset.manifest
    if split != design_split(m): raise ValueError('Expected canonical seed-42 design split')
    if m['task']!='maskopt': raise ValueError('Mask optimization dataset required')
    settings=ImagingConfig(Illumination.poles(.7,4,45)); optics=Optics(pixel_nm=m['pixel_nm']); obj=Objective(slope=18,tv=.01,binary=.01,risk=15)
    train=tuple(Disturbance(f,d) for f,d in product((-120,0,120),(.85,1,1.15)))
    test=tuple(Disturbance(f,d) for f,d in product((-160,-80,0,80,160),(.8,.9,1,1.1,1.2)))
    rows=[]; masks={}
    for sid in split[partition]['samples']:
        sample=dataset.load(sid); target=sample['target']; grid=MaskGrid(target.shape,2)
        training=InverseProblem(target,grid,settings,optics,train,1.6,obj)
        evaluation=InverseProblem(target,grid,settings,optics,test,1.6,obj)
        # No reference mask used to train or select candidates. Baseline uses tile target.
        for method in ('initial','gd','adam','random','gp-ei'):
            for seed in ((seeds[0],) if method in ('initial','gd','adam') else seeds):
                if method=='initial': p=grid.initial(target); trace={'units':0,'forward_calls':0,'gradient_calls':0,'seconds':0,'seed':seed}
                else: p,trace=equal_budget(training,method,budget,seed)
                metrics,mask=evaluate(evaluation,p); name=f'{sid}_{method}_{seed}'; masks[name]=mask
                rows.append({'sample':sid,'design':dataset.samples[sid]['design_id'],'method':method,'trace':trace,'metrics':metrics,'mask_sha256':hashlib.sha256(mask.tobytes()).hexdigest()})
        masks[sid+'_target']=target
        print(sid,'done',flush=True)
    summary={}
    for method in ('initial','gd','adam','random','gp-ei'):
        # Per-tile seed average then per-design average, so stochastic repeats do not overweight designs.
        rr=[r for r in rows if r['method']==method]; designs=sorted({r['design'] for r in rr}); stats={}
        fields={'nominal_iou':lambda r:r['metrics']['iou'],'mean_iou':lambda r:r['metrics']['mean_iou'],'worst_iou':lambda r:r['metrics']['worst_iou'],'l2_nm2':lambda r:r['metrics']['l2_area_nm2'],'pvb_envelope_nm2':lambda r:r['metrics']['pvb_envelope']['pvb_nm2'],'epe_target_mean_nm':lambda r:r['metrics']['epe']['target_to_print']['mean_nm'],'epe_target_violations':lambda r:r['metrics']['epe']['target_to_print']['violations'],'passing_corners':lambda r:r['metrics']['passing_corners'],'seconds':lambda r:r['trace']['seconds']}
        for key,fn in fields.items():
            values=[]
            for g in designs:
                tilevalues=[]
                for sid in sorted({r['sample'] for r in rr if r['design']==g}):
                    v=[fn(r) for r in rr if r['sample']==sid]; tilevalues.append(float(np.mean(v)) if all(x is not None for x in v) else None)
                values.append(float(np.mean(tilevalues)) if all(x is not None for x in tilevalues) else None)
            stats[key]=float(np.mean(values)) if all(x is not None for x in values) else None
        summary[method]=dict(**stats,runs=len(rr),designs=len(designs))
    from dataclasses import asdict
    return dict(version=__version__,source=m['source'],external_validation=False,software={'python':sys.version.split()[0],'numpy':np.__version__,'scipy':scipy.__version__,'platform':platform.platform()},partition=partition,split=split,budget=budget,seeds=list(seeds),optics=asdict(optics),settings=asdict(settings),objective=asdict(obj),dose=1.6,tile=2,training_corners=[asdict(c) for c in train],evaluation_corners=[asdict(c) for c in test],note='Equal forward-equivalent units, not equal time; gradient methods full tile space, random/GP same two-dimensional family. Fixed hyperparameters, per-layout optimisation, no learned model generalisation. EPE proxy, PVB all-corner envelope; not canonical OpenILT scores.',summary=summary,runs=rows),masks

def main():
    p=argparse.ArgumentParser(); p.add_argument('--output',type=Path,default=Path('results/mvp05/benchmark.json')); p.add_argument('--root',type=Path); p.add_argument('--manifest',type=Path); p.add_argument('--budget',type=int,default=40); p.add_argument('--partition',choices=('train','validation','test'),default='test'); a=p.parse_args(); a.output.parent.mkdir(parents=True,exist_ok=True)
    if a.root is None and a.manifest is None:
        root=a.output.parent/'synthetic-fixtures'; ids=fixtures(root); m=build_manifest(root,'SyntheticFixture',design_ids=ids,source='siliconzero-generated-synthetic-not-lithobench',pixel_nm=20)
        (a.output.parent/'manifest.json').write_text(json.dumps(m,indent=2)+'\n'); (a.output.parent/'design-map.json').write_text(json.dumps(ids,indent=2)+'\n')
    elif a.root is not None and a.manifest is not None: root=a.root; m=json.loads(a.manifest.read_text())
    else: p.error('Supply both root and manifest or neither')
    split=design_split(m); report,masks=run(Dataset(root,m),split,a.budget,partition=a.partition); a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n'); np.savez_compressed(a.output.with_suffix('.npz'),**masks)
if __name__=='__main__': main()

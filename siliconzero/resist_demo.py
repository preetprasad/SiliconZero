"""Matched fixed-mask and balanced-fit comparisons on fresh procedural designs."""
import json
from pathlib import Path
import numpy as np
from dataclasses import asdict
from .resist import Bake,CoupledTrial,fit_balanced
from .topology_inverse import upsample
from .inverse import MaskGrid
from .science import generate_designs,grouped_bootstrap
from .continuous import Setpoints
from .recovery_demo import REGIMES
from .risk import lower_cvar
from . import __version__
METHODS=('threshold-initial','coupled-initial','threshold-fit','coupled-fit')
ZERO=Bake(diffusion_nm2_s=0,loss_s=0); COUPLED=Bake()

def summarize(rows):
    result={}
    for key in sorted({(r['method'],r['regime'],r['pitch']) for r in rows}):
        a=[r for r in rows if tuple(r[k] for k in ('method','regime','pitch'))==key]; vals=[r['iou'] for r in a]
        result['|'.join(map(str,key))]=dict(n=len(a),iou=float(np.mean(vals)),cvar=lower_cvar(vals),defects=float(np.mean([r['defects'] for r in a])),cd=float(np.mean([r['cd_within'] for r in a])),passed=sum(r['passed'] for r in a),strict=sum(r['strict'] for r in a),max_iou=max(vals))
    return result

def run(root='results',groups=6,trials=4,steps=6,polish=3):
    if not 6<=groups<=24 or not 2<=trials<=32 or min(steps,polish)<1: raise ValueError('invalid budget')
    out=Path(root)/'mvp13'; out.mkdir(parents=True,exist_ok=True); arr,manifest=generate_designs(groups,130641); manifest=[r for r in manifest if r['sample'].endswith('_t0')]; old=set()
    for version in ('09','12'): old.update(r['sha256'] for r in json.loads((Path(root)/f'mvp{version}/manifest.json').read_text()))
    assert not old.intersection(r['sha256'] for r in manifest)
    rows=[]; diag=[]; traces={}; frames={}; arrays={}; resolution=[]
    for i,r in enumerate(manifest):
        sid=r['sample'].replace('sz09','sz13'); t=arr[r['sample']]; g=MaskGrid((64,64),2); m=g.binary(g.initial(t)); fine=upsample(t,2); base=upsample(m,2); variants={'threshold-initial':(base,1,ZERO),'coupled-initial':(base,1,COUPLED)}; traces[sid]={}; arrays[sid+'_target']=fine
        for name,bake in [('threshold-fit',ZERO),('coupled-fit',COUPLED)]:
            mask,e,tr=fit_balanced(t,m,1300000+i*1000,bake,steps,polish); variants[name]=(mask,e,bake); traces[sid][name]=tr
        for name,(mask,e,bake) in variants.items():
            arrays[sid+'_'+name]=mask
            for gi,(reg,noise) in enumerate(REGIMES.items()):
                for j in range(trials):
                    seed=1390000+i*10000+gi*1000+j; trial=CoupledTrial(fine,mask,seed,noise,bake=bake); v=trial.assess(Setpoints(),(e,),arrays=j==0)[0]; a=v.pop('arrays',None); rows.append(dict(sample=sid,method=name,regime=reg,pitch=10,trial=j,seed=seed,**v))
                    if a is not None: frames[sid+'|'+reg+'|'+name]=dict(target=fine.astype(int).tolist(),mask=mask.astype(int).tolist(),printed=a['printed'].astype(int).tolist(),metrics=v)
                    if j==0: diag.append(dict(sample=sid,method=name,regime=reg,seed=seed,candidates=[dict(dose=d,**q) for d in (.65,.85,1.05,1.3,1.6) for q in trial.assess(Setpoints(d))]))
        for pitch in (20,10,5):
            for j in range(trials):
                for name,bake in [('threshold-initial',ZERO),('coupled-initial',COUPLED)]:
                    seed=1380000+i*100+j; a=CoupledTrial(upsample(t,20//pitch),upsample(m,20//pitch),seed,REGIMES['mild'],pitch,bake=bake).assess(Setpoints(),(1,))[0]; resolution.append(dict(sample=sid,method=name,regime='mild',pitch=pitch,trial=j,seed=seed,**a))
        print('completed',sid,flush=True)
    comparison={}
    for reg in REGIMES:
        lookup={(r['sample'],r['trial'],r['method']):r['iou'] for r in rows if r['regime']==reg}; comparison[reg]=grouped_bootstrap([[lookup[s,j,'coupled-fit']-lookup[s,j,'threshold-fit'] for j in range(trials)] for s in traces])
    report=dict(version=__version__,external_validation=False,bake=asdict(COUPLED),groups=groups,trials=trials,steps=steps,polish=polish,layouts=list(traces),manifest=manifest,summary=summarize(rows),resolution_summary=summarize(resolution),paired=comparison,rows=rows,resolution=resolution,traces=traces,diagnostic=diagnostic(diag))
    for name,data in [('resist.json',report),('summary.json',{k:v for k,v in report.items() if k not in ('rows','resolution','traces')}),('candidates.json',diag),('gallery.json',frames)]: (out/name).write_text(json.dumps(data,allow_nan=False,separators=(',',':'))+'\n')
    np.savez_compressed(out/'masks.npz',**arrays); return report

def diagnostic(diag):
    a=[q for x in diag for q in x['candidates']]; return dict(n=len(a),passed=sum(q['passed'] for q in a),strict=sum(q['strict'] for q in a),max_iou=max(q['iou'] for q in a))
def audit(report,diag):
    good=summarize(report['rows'])==report['summary'] and summarize(report['resolution'])==report['resolution_summary'] and diagnostic(diag)==report['diagnostic'] and all(len(x['candidates'])==15 for x in diag)
    return dict(verified=good,rows=len(report['rows']),resolution=len(report['resolution']),candidates=report['diagnostic']['n'])

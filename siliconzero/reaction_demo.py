"""Executed controlled comparison, nested photon resolution audit and finite process window."""
import json
from pathlib import Path
from dataclasses import asdict,replace
import numpy as np
from .reaction import Kinetics,ReactionTrial,fit,solve,nested_photons,block_sum,REFERENCE_THRESHOLD,objectives,choose
from .resist import CoupledTrial,Bake
from .topology_inverse import upsample,config_at,settings_at,scaled_noise,cd_probes,cd_report
from .science import generate_designs,grouped_bootstrap
from .inverse import MaskGrid
from .stochastic import realize,overlay_image
from .optics import abbe
from .continuous import Setpoints
from .recovery_demo import REGIMES
from .physics import metrics
from .verification import topology,Acceptance
from .risk import lower_cvar
from . import __version__
KIN=Kinetics(steps=8)
METHODS=('linear','reaction-fixed','reaction-recipe','reaction-joint')

def summary(rows):
    out={}
    for method,reg,pitch in sorted({(r['method'],r['regime'],r['pitch']) for r in rows}):
        a=[r for r in rows if (r['method'],r['regime'],r['pitch'])==(method,reg,pitch)]; i=[r['iou'] for r in a]
        out[f'{method}|{reg}|{pitch}']=dict(n=len(a),iou=float(np.mean(i)),cvar=lower_cvar(i),defects=float(np.mean([r['defects'] for r in a])),cd=float(np.mean([r['cd_within'] for r in a])),passed=sum(r['passed'] for r in a),strict=sum(r['strict'] for r in a),max_iou=max(i))
    return out

def assess_opening(t,p,pitch):
    g=metrics(t,p); v=topology(t,p); cd=cd_report(p,cd_probes(t,pitch),pitch); passed=Acceptance().passes(g,v); return dict(iou=g['iou'],defects=sum(v[k] for k in ('missing_components','split_components','merged_components','extraneous_components')),passed=passed,strict=bool(passed and cd['cd_pass']),**cd)

def resolution(t,m,seed):
    cfg=config_at(5); n=REGIMES['mild']; r=realize(cfg.grid,scaled_noise(n,5),seed); image=abbe(upsample(m,4),r.disturbance.focus_nm,cfg.optics,settings_at(5)); image=overlay_image(image,r.overlay_xy_nm,5,r.noise.overlay_boundary); E=image*1.6*r.disturbance.dose_multiplier*r.dose_field
    nested=nested_photons(E,5,n.photons_per_unit,seed); rows=[]; counts=[]
    for f,(c,e) in nested.items():
        p=5*f; target=upsample(t,20//p); field=block_sum(r.threshold_field,f)/(f*f); counts.append(int(c.sum()))
        for name,opening in [('threshold',e>=.35*field),('linear',Bake().develop(e,.35*field,p)),('reaction',solve(e,p,KIN)[2]>=np.clip(REFERENCE_THRESHOLD*field,0,1))]:
            rows.append(dict(method=name,regime='mild',pitch=p,seed=seed,**assess_opening(target,opening,p)))
    assert len(set(counts))==1
    return rows,counts[0]

def convergence():
    y,x=np.indices((64,64)); a=.1+.8*((x-32)**2+(y-32)**2<100); ref=solve(a,10,replace(KIN,steps=256))[2]; rows=[]
    for s in (4,8,16,32,64,128):
        aa,q,p=solve(a,10,replace(KIN,steps=s)); rows.append(dict(steps=s,relative_l2=float(np.linalg.norm(p-ref)/np.linalg.norm(ref)),acid_min=float(aa.min()),quencher_min=float(q.min())))
    return rows

def process_summary(diag):
    a=[r for x in diag for r in x['candidates']]; by={}
    for m in sorted({x['method'] for x in diag}):
        for reg in REGIMES:
            b=[x for x in diag if x['method']==m and x['regime']==reg]; q=[r for x in b for r in x['candidates']]; by[m+'|'+reg]=dict(scenarios=len(b),any_pass=sum(any(r['passed'] for r in x['candidates']) for x in b),any_strict=sum(any(r['strict'] for r in x['candidates']) for x in b),best_mean=float(np.mean([max(r['iou'] for r in x['candidates']) for x in b])),max_iou=max(r['iou'] for r in q))
    return dict(n=len(a),passed=sum(r['passed'] for r in a),strict=sum(r['strict'] for r in a),max_iou=max(r['iou'] for r in a),by=by)

def run(root='results',groups=6,trials=4,rounds=2):
    if not 6<=groups<=24 or not 2<=trials<=16 or not 1<=rounds<=3: raise ValueError('budget')
    out=Path(root)/'mvp14'; out.mkdir(parents=True,exist_ok=True); arr,manifest=generate_designs(groups,140641); manifest=[r for r in manifest if r['sample'].endswith('_t0')]; old=set()
    for version in ('09','12','13'):
        f=Path(root)/f'mvp{version}/manifest.json'; data=json.loads(f.read_text()) if f.exists() else json.loads((Path(root)/f'mvp{version}/resist.json').read_text())['manifest']; old.update(r['sha256'] for r in data)
    assert not old.intersection(r['sha256'] for r in manifest)
    rows=[]; res=[]; counts=[]; diag=[]; traces={}; arrays={}; frames={}
    for i,r in enumerate(manifest):
        sid=r['sample'].replace('sz09','sz14'); t=arr[r['sample']]; g=MaskGrid((64,64),2); m=g.binary(g.initial(t)); fine=upsample(t,2); mask=upsample(m,2); arrays[sid+'_target']=fine; traces[sid]={}; base=dict(dose=1.6,temperature_k=373.15,seconds=60.,etch=1); variants={'linear':(mask,base),'reaction-fixed':(mask,base)}
        for name,joint in [('reaction-recipe',False),('reaction-joint',True)]:
            mm,rr,tr=fit(fine,mask,1400000+i*1000,joint,rounds,KIN); variants[name]=(mm,rr); traces[sid][name]=tr
        for name,(mm,rec) in variants.items():
            arrays[sid+'_'+name]=mm; k=replace(KIN,temperature_k=rec['temperature_k'],seconds=rec['seconds']); control=Setpoints(rec['dose']); etch=rec['etch']
            for gi,(reg,n) in enumerate(REGIMES.items()):
                for j in range(trials):
                    seed=1490000+i*10000+gi*1000+j; tr=CoupledTrial(fine,mm,seed,n) if name=='linear' else ReactionTrial(fine,mm,seed,n,kinetics=k); v=tr.assess(control,(etch,),arrays=j==0)[0]; a=v.pop('arrays',None); rows.append(dict(sample=sid,method=name,regime=reg,pitch=10,trial=j,seed=seed,**v))
                    if a is not None: frames[sid+'|'+reg+'|'+name]=dict(target=fine.astype(int).tolist(),mask=mm.astype(int).tolist(),printed=a['printed'].astype(int).tolist(),metrics=v)
                if name in ('reaction-fixed','reaction-joint'):
                    # independent diagnostic seed, same across masks; 3x3x3 candidate process window
                    seed=1480000+i*10000+gi*1000; tr=ReactionTrial(fine,mm,seed,n,kinetics=k); candidates=[]
                    for temp in (365.15,373.15,381.15):
                        tr.kinetics=replace(KIN,temperature_k=temp,seconds=rec['seconds'])
                        for d in (1.05,1.3,1.6): candidates.extend(dict(dose=d,temperature_k=temp,seconds=rec['seconds'],**q) for q in tr.assess(Setpoints(d)))
                    diag.append(dict(sample=sid,method=name,regime=reg,seed=seed,candidates=candidates))
        for j in range(2):
            rr,c=resolution(t,m,1470000+i*100+j); res.extend(dict(sample=sid,**v) for v in rr); counts.append(dict(sample=sid,trial=j,total_at_each_resolution=c))
        print('completed',sid,flush=True)
    paired={}
    for reg in REGIMES:
        lookup={(r['sample'],r['trial'],r['method']):r['iou'] for r in rows if r['regime']==reg}; paired[reg]=grouped_bootstrap([[lookup[s,j,'reaction-joint']-lookup[s,j,'reaction-recipe'] for j in range(trials)] for s in traces])
    report=dict(version=__version__,external_validation=False,kinetics=asdict(KIN),reference_threshold=REFERENCE_THRESHOLD,groups=groups,trials=trials,rounds=rounds,manifest=manifest,layouts=list(traces),summary=summary(rows),resolution_summary=summary(res),convergence=convergence(),photon_counts=counts,paired=paired,rows=rows,resolution=res,traces=traces,diagnostic=process_summary(diag))
    for name,d in [('reaction.json',report),('summary.json',{k:v for k,v in report.items() if k not in ('rows','resolution','traces')}),('candidates.json',diag),('gallery.json',frames)]: (out/name).write_text(json.dumps(d,allow_nan=False,separators=(',',':'))+'\n')
    np.savez_compressed(out/'masks.npz',**arrays); return report

def audit(report,diag):
    good=summary(report['rows'])==report['summary'] and summary(report['resolution'])==report['resolution_summary'] and process_summary(diag)==report['diagnostic'] and all(len(x['candidates'])==27 for x in diag)
    for variants in report['traces'].values():
        for tr in variants.values():
            i,f=choose(tr['records']); good=good and i==tr['selected'] and f==tr['front'] and all(np.allclose(objectives(r['rows']),r['objectives']) for r in tr['records'])
    return dict(verified=bool(good),rows=len(report['rows']),resolution=len(report['resolution']),candidates=report['diagnostic']['n'])

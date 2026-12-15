"""Fresh-design benchmark, with independent fit, selection and evaluation seed ranges."""
import json,argparse,time
from pathlib import Path
import numpy as np
from .topology_inverse import fit,PhysicalTrial,scaled_noise,config_at,upsample,score
from .science import generate_designs,digest,grouped_bootstrap
from .continuous import Setpoints
from .recovery_demo import REGIMES
from .risk import lower_cvar
from .stochastic import shot_exposure
from . import __version__

METHODS=('initial','coarse-pixel','multires-pixel','multires-topology')

def summary(rows):
    result={}
    for m in METHODS:
        result[m]={}
        for g in REGIMES:
            a=[r for r in rows if r['method']==m and r['regime']==g]
            if not a: continue
            x=[r['iou'] for r in a]; result[m][g]=dict(n=len(a),mean_iou=float(np.mean(x)),max_iou=max(x),cvar10=lower_cvar(x),defects=float(np.mean([r['defects'] for r in a])),cd_mean_nm=float(np.mean([r['cd_mean_nm'] for r in a])),cd_within=float(np.mean([r['cd_within'] for r in a])),passed=sum(r['passed'] for r in a),strict=sum(r['strict'] for r in a),topology_free=sum(r['defects']==0 for r in a))
    return result

def photon_study():
    rows=[]; rng=np.random.default_rng(12041); E=.5
    # Compare fixed 20nm footprint after averaging independent fine-pixel samples.
    for pitch in (20,10,5):
        P=400*(pitch/20)**2; n=(20//pitch)**2; samples=shot_exposure(np.full((20000,n),E),P,rng).mean(axis=1)
        rows.append(dict(pitch_nm=pitch,photons_per_unit=P,pixels_per_footprint=n,mean=float(samples.mean()),variance=float(samples.var()),expected_mean=E,expected_variance=E/400))
    return rows

def run(root='results',groups=12,trials=8,steps=8,polish=6,diagnostic_trials=2):
    if not 6<=groups<=48 or not 1<=diagnostic_trials<=trials or min(steps,polish)<1: raise ValueError('Invalid sizes')
    root=Path(root); out=root/'mvp12'; out.mkdir(parents=True,exist_ok=True)
    arrays,manifest=generate_designs(groups,120641); old=json.loads((root/'mvp09/manifest.json').read_text()); prior={r['sha256'] for r in old}; assert not prior.intersection(r['sha256'] for r in manifest)
    # One tile per newly generated original design. All are known targets for per-design optimization; no population policy training.
    manifest=[dict(r,sample=r['sample'].replace('sz09','sz12'),design=r['design'].replace('sz09','sz12'),partition='evaluation',source_seed=120641) for r in manifest if r['sample'].endswith('_t0')]
    rows=[]; diagnostic=[]; selected=[]; traces={}; data={}; gallery={}; resolution=[]; counts=dict(selection_recipes=0,fit_objectives=0,fit_gradients=0,evaluation_recipes=0,diagnostic_recipes=0,resolution_recipes=0)
    start=time.perf_counter()
    for i,r in enumerate(manifest):
        sid=r['sample']; t=arrays[sid.replace('sz12','sz09')]; fine=upsample(t,2); from .inverse import MaskGrid
        initial=MaskGrid(t.shape,2).binary(MaskGrid(t.shape,2).initial(t)); variants={'initial':(upsample(initial,2),1)}; traces[sid]={}; data[sid+'_target']=fine
        for m in METHODS[1:]:
            mask,e,tr=fit(t,initial,1200000+i*1000,m,steps,polish); variants[m]=(mask,e); traces[sid][m]=tr; counts['selection_recipes']+=tr['selection_recipes']; counts['fit_objectives']+=sum(x['calls'] for x in tr['stages'])+1; counts['fit_gradients']+=sum(x['gradients'] for x in tr['stages'])+1
        for m,(mask,e) in variants.items(): data[sid+'_'+m]=mask
        for gi,(g,noise) in enumerate(REGIMES.items()):
            for j in range(trials):
                seed=1290000+i*10000+gi*1000+j
                for m,(mask,e) in variants.items():
                    trial=PhysicalTrial(fine,mask,seed,noise); vals=trial.assess(Setpoints(),(e,),arrays=j==0); v=vals[0]; frame=v.pop('arrays',None); row=dict(sample=sid,design=r['design'],regime=g,trial=j,seed=seed,method=m,**v); rows.append(row); counts['evaluation_recipes']+=1
                    if frame is not None: gallery[sid+'|'+g+'|'+m]=dict(target=fine.astype(int).tolist(),mask=mask.astype(int).tolist(),printed=frame['printed'].astype(int).tolist(),metrics=v)
                    if j<diagnostic_trials:
                        cand=[dict(dose=d,**q) for d in (.65,.85,1.05,1.3,1.6) for q in trial.assess(Setpoints(d))]; counts['diagnostic_recipes']+=len(cand); key={k:row[k] for k in ('sample','design','regime','trial','seed','method')}; diagnostic.append(dict(**key,candidates=cand)); best=max(cand,key=lambda x:(x['iou'],-x['defects'])); selected.append(dict(key|best|dict(passed=any(x['passed'] for x in cand),strict=any(x['strict'] for x in cand))))
        # Resolution study on first 4 groups, same physical mask and scanner controls, not pathwise matched fields.
        if i<4:
            m,e=variants['multires-topology']; coarse=m[::2,::2]
            for pitch in (20,10,5):
                for j in range(4):
                    v=PhysicalTrial(upsample(t,20//pitch),upsample(coarse,20//pitch),1280000+i*100+j,REGIMES['mild'],pitch).assess(Setpoints(),(e,))[0]; resolution.append(dict(sample=sid,pitch_nm=pitch,trial=j,**v)); counts['resolution_recipes']+=1
        print('completed',sid,flush=True)
    comparisons={}
    for g in REGIMES:
        lookup={(r['sample'],r['trial'],r['method']):r['iou'] for r in rows if r['regime']==g}; comparisons[g]=grouped_bootstrap([[lookup[s['sample'],j,'multires-topology']-lookup[s['sample'],j,'multires-pixel'] for j in range(trials)] for s in manifest]) if trials>=2 else None
    res=dict(version=__version__,external_validation=False,manifest=manifest,layouts=[r['sample'] for r in manifest],trials=trials,steps=steps,polish=polish,diagnostic_trials=diagnostic_trials,counts=counts,summary=summary(rows),diagnostic_summary=summary(selected),photon_study=photon_study(),resolution=resolution,paired_topology_vs_pixel=comparisons,traces=traces,rows=rows,elapsed_seconds=time.perf_counter()-start,notes='Fresh synthetic known-target fitting, independent evaluation disturbance seeds. All methods evaluated at 10 nm with area-scaled photons. Initial mask unoptimised; all fitted methods same number of steps and selection candidate cap; fine FFTs cost more. Diagnostic is finite privileged dose/etch search, not deployable. Strict includes CD constraint; old acceptance unchanged. No RL training.')
    for name,value in [('topology',res),('summary',{k:v for k,v in res.items() if k not in ('rows','traces')}),('candidates',diagnostic),('gallery',gallery),('manifest',manifest)]: (out/(name+'.json')).write_text(json.dumps(value,**({'separators':(',',':')} if name=='gallery' else {'indent':2}),allow_nan=False)+'\n')
    np.savez_compressed(out/'masks.npz',**data); return res

def audit(report,records):
    errors=[]; chosen=[]; seen=set(); count=0
    expected={(s,g,j,m) for s in report['layouts'] for g in REGIMES for j in range(report['diagnostic_trials']) for m in METHODS}
    for rec in records:
        key=tuple(rec[k] for k in ('sample','regime','trial','method')); a=rec['candidates']; count+=len(a)
        if key in seen or key not in expected: errors.append('duplicate/unknown candidate case')
        seen.add(key)
        if [(x['dose'],x['etch']) for x in a]!=[(d,e) for d in (.65,.85,1.05,1.3,1.6) for e in range(3)]: errors.append('invalid candidate grid'); continue
        if any(x['passed']!=(x['iou']>=.9 and x['defects']==0) or x['strict']!=(x['passed'] and x['cd_pass']) for x in a): errors.append('invalid acceptance')
        best=max(a,key=lambda x:(x['iou'],-x['defects'])); chosen.append(dict({k:v for k,v in rec.items() if k!='candidates'}|best|dict(passed=any(x['passed'] for x in a),strict=any(x['strict'] for x in a))))
    if seen!=expected or count!=report['counts']['diagnostic_recipes']: errors.append('incomplete candidates')
    rows=report['rows']; keys=[tuple(r[k] for k in ('sample','regime','trial','method')) for r in rows]; expected_eval={(s,g,j,m) for s in report['layouts'] for g in REGIMES for j in range(report['trials']) for m in METHODS}
    if set(keys)!=expected_eval or len(keys)!=len(expected_eval): errors.append('incomplete evaluation')
    if any(r['passed']!=(r['iou']>=.9 and r['defects']==0) or r['strict']!=(r['passed'] and r['cd_pass']) for r in rows): errors.append('invalid evaluation acceptance')
    if summary(rows)!=report['summary'] or summary(chosen)!=report['diagnostic_summary']: errors.append('summary mismatch')
    return dict(verified=not errors,errors=errors,candidates=count,evaluations=len(rows))

def main():
    p=argparse.ArgumentParser(); p.add_argument('--results',default='results'); p.add_argument('--groups',type=int,default=12); p.add_argument('--trials',type=int,default=8); p.add_argument('--steps',type=int,default=8); p.add_argument('--polish',type=int,default=6); p.add_argument('--diagnostic-trials',type=int,default=2); a=p.parse_args(); run(a.results,a.groups,a.trials,a.steps,a.polish,a.diagnostic_trials)
if __name__=='__main__': main()

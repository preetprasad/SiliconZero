"""Reproducible pilot; per-design mask fitting on training disturbances, fresh evaluation seeds."""
import json,argparse
from pathlib import Path
from dataclasses import asdict
import numpy as np
from . import __version__
from .release import load_sample
from .continuous import Trial,Setpoints,candidates,scan,select
from .stochastic_inverse import ensemble,fit_mask,convergence
from .stochastic import NoiseConfig
from .contracts import ProcessConfig
from .stochastic_demo import MILD,STRESS
from .risk import lower_cvar
from .inverse import mask_audit

REGIMES={'mild':MILD,'stress':STRESS,'ood':NoiseConfig(focus_sd_nm=110,dose_log_sd=.10,overlay_sd_nm=13,spatial_dose_log_sd=.08,threshold_log_sd=.09,photons_per_unit=60,metrology_ratio_sd=.08)}

def summary(rows):
    out={}
    for method in sorted({r['method'] for r in rows}):
        out[method]={}
        for regime in REGIMES:
            a=[r for r in rows if r['method']==method and r['regime']==regime]; x=[r['iou'] for r in a]
            if x: out[method][regime]=dict(n=len(a),mean_iou=float(np.mean(x)),max_iou=max(x),pooled_cvar10=lower_cvar(x),mean_defects=float(np.mean([r['defects'] for r in a])),passed=sum(r['passed'] for r in a),topology_free=sum(r['defects']==0 for r in a))
    return out

def run(root='results',layouts=4,trials=12,steps=16,polish=18,power=4,diagnostic_trials=4):
    root=Path(root); out=root/'mvp11'; out.mkdir(parents=True,exist_ok=True); cfg=ProcessConfig()
    manifest=json.loads((root/'mvp09/manifest.json').read_text()); ids=[]; groups=set()
    for r in manifest:
        if r['partition']=='test' and r['design'] not in groups:
            ids.append(r['sample']); groups.add(r['design'])
    if not 1<=layouts<=len(ids) or min(trials,steps,polish,diagnostic_trials)<1 or diagnostic_trials>trials: raise ValueError('Invalid pilot sizes')
    ids=ids[:layouts]; rows=[]; audit=[]; fitting={}; arrays={}; gallery={}; counts=dict(fit_objectives=0,fit_gradients=0,fit_ensemble_forward_equivalents=0,etch_selection_recipes=0,evaluation_recipes=0,diagnostic_recipes=0)
    _,_,controls=candidates(power,11001)
    for ix,sample in enumerate(ids):
        target,mask,meta=load_sample(root,sample); base=1100000+ix*1000; rr=ensemble(cfg,base,6); quiet=ensemble(cfg,base,6,NoiseConfig()); fitting[sample]={}; variants={'archived-adam':(mask,Setpoints(),1)}
        for name,rs,joint in [('quiet-refit',quiet,False),('stochastic-mask',rr,False),('joint-mask-control',rr,True)]:
            m,c,trace=fit_mask(target,mask,rs,steps=steps,polish_budget=polish,joint=joint)
            # Etch selection on separate fit-time disturbances; no evaluation information.
            scores=[[],[],[]]
            for j in range(6):
                noise=MILD if j%2==0 else STRESS
                for r in Trial(target,m,base+100+j,noise).assess(c): scores[r['etch']].append(r['iou']); counts['etch_selection_recipes']+=1
            etch=int(np.argmax(np.mean(scores,axis=1))); variants[name]=(m,c,etch); fitting[sample][name]=dict(trace=trace,control=asdict(c),etch=etch,etch_train_mean=list(map(float,np.mean(scores,axis=1))),seeds=[r.seed for r in rs],etch_seeds=list(range(base+100,base+106)))
            counts['fit_objectives']+=trace['objective_calls']; counts['fit_gradients']+=trace['gradient_calls']; counts['fit_ensemble_forward_equivalents']+=6*(trace['objective_calls']+trace['gradient_calls'])
        arrays[sample+'_target']=target
        for name,(m,c,e) in variants.items(): arrays[sample+'_'+name]=m
        for gi,(regime,noise) in enumerate(REGIMES.items()):
            for j in range(trials):
                seed=1190000+ix*10000+gi*1000+j
                for method,(m,c,e) in variants.items():
                    r=Trial(target,m,seed,noise).assess(c,(e,),arrays=(j==0))[0]; frame=r.pop('arrays',None); rows.append(dict(sample=sample,design=meta['design'],regime=regime,trial=j,seed=seed,method=method,**r)); counts['evaluation_recipes']+=1
                    if frame is not None: gallery[sample+'|'+regime+'|'+method]=dict(mask=frame['mask'].astype(int).tolist(),target=frame['target'].astype(int).tolist(),printed=frame['printed'].astype(int).tolist(),metrics=r)
                if j<diagnostic_trials:
                    # Identical candidate list on archived and newly fitted mask; privileged diagnostic.
                    for method in variants:
                        m,c,e=variants[method]
                        # Both get same extra fitted setpoint, to ensure exact candidate parity.
                        joint_c=variants['joint-mask-control'][1]; options=controls+[joint_c] if joint_c not in controls else controls
                        values=scan(Trial(target,m,seed,noise),options); counts['diagnostic_recipes']+=len(values)
                        audit.append(dict(sample=sample,design=meta['design'],regime=regime,trial=j,seed=seed,method=method+'-hindsight',candidates=values))
        print('completed',sample,flush=True)
    diag=[]
    for rec in audit:
        v=select(rec['candidates']); a=select(rec['candidates'],'acceptance'); diag.append({**{k:v for k,v in rec.items() if k!='candidates'},**v,'passed':a['passed']})
    result=dict(version=__version__,external_validation=False,layouts=ids,design_groups=len(ids),trials=trials,diagnostic_trials=diagnostic_trials,steps=steps,polish_budget=polish,sobol_power=power,counts=counts,fitting=fitting,summary=summary(rows),diagnostic_summary=summary(diag),convergence=convergence(),noise_regimes={k:asdict(v) for k,v in REGIMES.items()},rows=rows,notes='Per-design optimisation with known target and independent fit disturbances; reused archived designs, not new design-generalization. Quiet sigmoid differs from stochastic exact Poisson probability. Fit cost excludes kernel compilation, selection and inference. Hindsight has privileged access; finite samples not universal feasibility. Joint variant has additional objective calls. Etch selection uses training seeds. No additional RL.')
    for name,value in [('recovery',result),('candidates',audit),('gallery',gallery)]: (out/(name+'.json')).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    np.savez_compressed(out/'masks.npz',**arrays)
    (out/'summary.json').write_text(json.dumps({k:v for k,v in result.items() if k not in ('rows','fitting')},indent=2)+'\n')
    return result

def main():
    p=argparse.ArgumentParser(); p.add_argument('--results',default='results'); p.add_argument('--layouts',type=int,default=4); p.add_argument('--trials',type=int,default=12); p.add_argument('--steps',type=int,default=16); p.add_argument('--polish',type=int,default=18); p.add_argument('--power',type=int,default=4); p.add_argument('--diagnostic-trials',type=int,default=4); a=p.parse_args(); run(a.results,a.layouts,a.trials,a.steps,a.polish,a.power,a.diagnostic_trials)


def audit_recovery(report,records):
    """Check archived metrics and complete paired candidate set; not a physics replay."""
    errors=[]; seen=set(); chosen=[]; count=0
    _,_,controls=candidates(report['sobol_power'],11001)
    expected_cases={(s,g,j,m) for s in report['layouts'] for g in REGIMES for j in range(report['diagnostic_trials']) for m in ('archived-adam','quiet-refit','stochastic-mask','joint-mask-control')}
    for rec in records:
        sample=rec['sample']; key=(sample,rec['regime'],rec['trial'],rec['method'].removesuffix('-hindsight'))
        if key in seen or key not in expected_cases: errors.append('duplicate or unknown candidate case'); continue
        seen.add(key); rr=rec['candidates']; count+=len(rr)
        c=Setpoints(**report['fitting'][sample]['joint-mask-control']['control']); options=controls+[c] if c not in controls else controls
        if [(x['control'],x['etch']) for x in rr]!=[(asdict(c),e) for c in options for e in range(3)]: errors.append('candidate sequence mismatch'); continue
        if any(x['passed']!=(x['iou']>=.9 and x['defects']==0) for x in rr): errors.append('candidate acceptance mismatch')
        chosen.append({**{k:v for k,v in rec.items() if k!='candidates'},**select(rr),'passed':select(rr,'acceptance')['passed']})
    if seen!=expected_cases or count!=report['counts']['diagnostic_recipes']: errors.append('incomplete diagnostic')
    rows=report['rows']; keys=[(r['sample'],r['regime'],r['trial'],r['method']) for r in rows]
    expected={(s,g,j,m) for s in report['layouts'] for g in REGIMES for j in range(report['trials']) for m in ('archived-adam','quiet-refit','stochastic-mask','joint-mask-control')}
    if set(keys)!=expected or len(keys)!=len(expected) or len(rows)!=report['counts']['evaluation_recipes']: errors.append('incomplete evaluation')
    if any(r['passed']!=(r['iou']>=.9 and r['defects']==0) for r in rows): errors.append('evaluation acceptance mismatch')
    if summary(rows)!=report['summary'] or summary(chosen)!=report['diagnostic_summary']: errors.append('summary mismatch')
    return dict(verified=not errors,candidate_count=count,evaluation_count=len(rows),errors=errors)

if __name__=='__main__': main()

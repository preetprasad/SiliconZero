"""Synthetic calibration and matched sampled-budget mask/process-window benchmark."""
import json
from pathlib import Path
from dataclasses import asdict,replace
import numpy as np
from .chemical_adjoint import Ramp,ChemicalSolver,ChemicalInverse,RampTrial,calibrate,robust_select
from .reaction import Kinetics,objectives
from .reaction_demo import summary
from .recovery_demo import REGIMES
from .science import generate_designs,grouped_bootstrap
from .topology_inverse import config_at,settings_at,scaled_noise,upsample
from .stochastic_inverse import ensemble
from .inverse import MaskGrid,mask_audit
from .continuous import Setpoints
from . import __version__
KIN=Kinetics(steps=8)
BASE=(1.6,373.15,373.15,60.)
METHODS=('fixed','recipe','random-joint','adjoint-joint')

def calibration_demo():
    rng=np.random.default_rng(150642); true=replace(KIN,acid_diffusion=9.,quencher_diffusion=2.5,neutralization=.1,acid_loss=.006,deprotection=.046,steps=16)
    initial=replace(KIN,steps=16); y,x=np.indices((20,20)); pattern=.08+.8*((x-10)**2+(y-10)**2<36); uniform=np.full_like(pattern,.4); sig=.003
    def exp(a,r,t):
        clean=ChemicalSolver(a.shape,10,replace(true,seconds=t),r).forward(a)[2]
        return dict(exposure=a,measured=clean+rng.normal(0,sig,a.shape),pitch=10,ramp=r,seconds=t,sigma=sig,clean=clean)
    uniform_data=[exp(uniform,Ramp(373.15,373.15),60)]
    training=[exp(pattern,Ramp(365.15,381.15),45),exp(pattern,Ramp(381.15,381.15),75),exp(pattern.T*.65,Ramp(357.15,373.15),60),exp(uniform,Ramp(369.15,369.15),30)]
    hold=[exp(pattern*.8,Ramp(377.15,389.15),55),exp(pattern,Ramp(361.15,369.15),80)]
    results={}
    for name,data in [('uniform',uniform_data),('diverse',training)]:
        fit,info=calibrate(data,initial); errs=[]
        for e in hold:
            pred=ChemicalSolver(e['exposure'].shape,10,replace(fit,seconds=e['seconds']),e['ramp']).forward(e['exposure'])[2]; errs.append(float(np.sqrt(np.mean((pred-e['clean'])**2))))
        results[name]=dict(fit=asdict(fit),diagnostics=info,holdout_rmse=errs)
    def encode(e): return {**{k:v.tolist() for k,v in e.items() if isinstance(v,np.ndarray)},'pitch':e['pitch'],'seconds':e['seconds'],'sigma':e['sigma'],'ramp':asdict(e['ramp'])}
    return dict(source='synthetic same-model noisy deprotection measurements only',truth=asdict(true),initial=asdict(initial),results=results,training=[encode(e) for e in training],uniform=[encode(e) for e in uniform_data],holdout=[encode(e) for e in hold])

def robust_record(rows,recipe,mask,grid):
    obj=objectives(rows); worst=min(np.mean([r['iou'] for r in rows if r['regime']==g]) for g in REGIMES)
    return dict(recipe=list(recipe),objectives=[*obj,float(worst)],passed=sum(r['passed'] for r in rows),strict=sum(r['strict'] for r in rows),rows=rows,perimeter=mask_audit(grid.binary(mask),grid.tile)['perimeter_pixel_edges'])

def assess(t,m,recipe,seed,reg,etch=(0,1,2),arrays=False):
    dose,a,b,sec=recipe
    return RampTrial(t,m,seed,REGIMES[reg],kinetics=replace(KIN,seconds=sec),ramp=Ramp(a,b)).assess(Setpoints(dose),etch,arrays=arrays)

def fit(t,m,seed,method,rounds):
    if method not in METHODS[1:] or not 1<=rounds<=12: raise ValueError('method/rounds')
    grid=MaskGrid(t.shape,4); initial=grid.initial(m); p=initial.copy(); cap=2*mask_audit(m,4)['perimeter_pixel_edges']; rng=np.random.default_rng(seed); records=[]; states=[]; costs=dict(forward=0,adjoint=0,sampled=0)
    cfg=config_at(10); rs=tuple(ensemble(cfg,seed+10+i,1,scaled_noise(REGIMES[r],10))[0] for i,r in enumerate(REGIMES))
    def problem(recipe):
        d,a,b,s=recipe; return ChemicalInverse(t,grid,rs,control=Setpoints(d),config=cfg,settings=settings_at(10),kin=replace(KIN,seconds=s),ramp=Ramp(a,b))
    def evaluate(q,recipe):
        rows=[dict(regime=r,**v) for i,r in enumerate(REGIMES) for v in assess(t,grid.binary(q),recipe,seed+i,r)]; costs['sampled']+=len(rows)
        for e in range(3):
            records.append(dict(etch=e,**robust_record([v for v in rows if v['etch']==e],recipe,q,grid))); states.append(q.copy())
    def valid(q): return q.any() and mask_audit(grid.binary(q),4)['perimeter_pixel_edges']<=cap
    evaluate(p,BASE)
    for j in range(rounds):
        i,_=robust_select(records); p=states[i]; d,a,b,s=records[i]['recipe']; sign=1 if j%2==0 else -1
        # One shared process proposal, one mask or process proposal per round.
        process=(float(np.clip(d-sign*.15,.65,1.6)),float(np.clip(a+sign*4,350,400)),float(np.clip(b-sign*4,350,400)),float(np.clip(s+sign*10,30,90)))
        evaluate(p,process)
        prob=problem((d,a,b,s))
        if method=='adjoint-joint':
            _,g=prob.value_grad(p,gradient=True); costs['forward']+=1; costs['adjoint']+=1; order=np.argsort((g*(1-2*p)).ravel()); q=p.copy()
            # Block proposals up to four tiles, enforce hard constraints for each flip.
            changed=0
            for ix in order:
                if g.ravel()[ix]*(1-2*p.ravel()[ix])>=0: break
                v=q.copy(); v.ravel()[ix]=1-v.ravel()[ix]
                if valid(v): q=v; changed+=1
                if changed>=4: break
            evaluate(q,(d,a,b,s))
        elif method=='random-joint':
            candidates=[]
            for _ in range(2):
                q=p.copy(); changed=0
                for ix in rng.permutation(p.size):
                    v=q.copy(); v.ravel()[ix]=1-v.ravel()[ix]
                    if valid(v): q=v; changed+=1
                    if changed>=4: break
                val,_=prob.value_grad(q,gradient=False); costs['forward']+=1; candidates.append((val,q))
            evaluate(min(candidates,key=lambda x:x[0])[1],(d,a,b,s))
        else:
            options=[(float(np.clip(d-sign*.1,.65,1.6)),a,b,s),(d,float(np.clip(a-sign*6,350,400)),float(np.clip(b+sign*6,350,400)),s)]
            options=[(problem(r).value_grad(p,gradient=False)[0],r) for r in options]; costs['forward']+=2
            evaluate(p,min(options,key=lambda x:x[0])[1])
    i,front=robust_select(records); assert costs['sampled']==9*(1+2*rounds) and costs['forward']+costs['adjoint']==2*rounds
    return grid.binary(states[i]),records[i],dict(records=records,selected=i,front=front,budget=costs,perimeter_cap=cap,changed_tiles=int(np.sum(states[i]!=initial)))

def diagnostic_summary(diag):
    rows=[q for d in diag for q in d['candidates']]; return dict(n=len(rows),passed=sum(r['passed'] for r in rows),strict=sum(r['strict'] for r in rows),max_iou=max(r['iou'] for r in rows),by={m+'|'+g:dict(scenarios=len(a),any_strict=sum(any(r['strict'] for r in d['candidates']) for d in a),mean_best=float(np.mean([max(r['iou'] for r in d['candidates']) for d in a]))) for m in ('fixed','adjoint-joint') for g in REGIMES for a in [[d for d in diag if d['method']==m and d['regime']==g]]})

def run(root='results',groups=8,trials=4,rounds=4):
    if not 6<=groups<=24 or not 2<=trials<=16 or not 1<=rounds<=12: raise ValueError('budget')
    root=Path(root); out=root/'mvp15'; out.mkdir(parents=True,exist_ok=True); arr,manifest=generate_designs(groups,150641); manifest=[r for r in manifest if r['sample'].endswith('_t0')]; old=set()
    for v in ('09','12','13','14'):
        f=root/f'mvp{v}/manifest.json'; data=json.loads(f.read_text()) if f.exists() else json.loads((root/f'mvp{v}'/({'13':'resist.json','14':'reaction.json'}[v])).read_text())['manifest']; old.update(r['sha256'] for r in data)
    assert not old.intersection(r['sha256'] for r in manifest)
    cal=calibration_demo(); (out/'calibration.json').write_text(json.dumps(cal,allow_nan=False)+'\n'); rows=[]; diag=[]; traces={}; arrays={}; frames={}
    for i,r in enumerate(manifest):
        sid=r['sample'].replace('sz09','sz15'); t0=arr[r['sample']]; g=MaskGrid((64,64),2); t=upsample(t0,2); m=upsample(g.binary(g.initial(t0)),2); arrays[sid+'_target']=t; traces[sid]={}; variants={'fixed':(m,dict(recipe=BASE,etch=1))}
        for method in METHODS[1:]:
            mm,rec,tr=fit(t,m,1500000+i*1000,method,rounds); variants[method]=(mm,rec); traces[sid][method]=tr
        for method,(mm,rec) in variants.items():
            arrays[sid+'_'+method]=mm
            for gi,reg in enumerate(REGIMES):
                for j in range(trials):
                    seed=1590000+i*10000+gi*1000+j; v=assess(t,mm,rec['recipe'],seed,reg,(rec['etch'],),arrays=j==0)[0]; a=v.pop('arrays',None); rows.append(dict(sample=sid,method=method,regime=reg,pitch=10,trial=j,seed=seed,**v))
                    if a is not None: frames[sid+'|'+reg+'|'+method]=dict(target=t.astype(int).tolist(),mask=mm.astype(int).tolist(),printed=a['printed'].astype(int).tolist(),metrics=v)
                if method in ('fixed','adjoint-joint'):
                    seed=2500000+i*10000+gi*1000; candidates=[]
                    for a,b in ((365.15,381.15),(373.15,373.15),(381.15,365.15)):
                        for dose in (1.05,1.3,1.6):
                            recipe=(dose,a,b,60.); candidates.extend(dict(recipe=recipe,**v) for v in assess(t,mm,recipe,seed,reg))
                    diag.append(dict(sample=sid,method=method,regime=reg,seed=seed,candidates=candidates))
        print('completed',sid,flush=True)
    paired={}
    for reg in REGIMES:
        lookup={(r['sample'],r['trial'],r['method']):r['iou'] for r in rows if r['regime']==reg}; paired[reg]=grouped_bootstrap([[lookup[s,j,'adjoint-joint']-lookup[s,j,'random-joint'] for j in range(trials)] for s in traces])
    # Ramped time-step convergence, same initial state and physical schedule.
    a=np.full((32,32),.12); a[8:24,10:22]=.85; ramp=Ramp(365.15,381.15); ref=ChemicalSolver(a.shape,10,replace(KIN,steps=256),ramp).forward(a)[2]; conv=[dict(steps=n,relative_l2=float(np.linalg.norm(ChemicalSolver(a.shape,10,replace(KIN,steps=n),ramp).forward(a)[2]-ref)/np.linalg.norm(ref))) for n in (4,8,16,32,64,128)]
    report=dict(version=__version__,external_validation=False,groups=groups,trials=trials,rounds=rounds,manifest=manifest,layouts=list(traces),summary=summary(rows),paired=paired,convergence=conv,calibration=cal['results'],rows=rows,traces=traces,diagnostic=diagnostic_summary(diag));
    for name,d in [('chemical.json',report),('summary.json',{k:v for k,v in report.items() if k not in ('rows','traces')}),('candidates.json',diag),('gallery.json',frames)]: (out/name).write_text(json.dumps(d,allow_nan=False,separators=(',',':'))+'\n')
    np.savez_compressed(out/'masks.npz',**arrays); return report

def audit(report,diag):
    good=summary(report['rows'])==report['summary'] and diagnostic_summary(diag)==report['diagnostic'] and all(len(d['candidates'])==27 for d in diag)
    eval_seeds={r['seed'] for r in report['rows']}; diag_seeds={d['seed'] for d in diag}; fit_seeds={1500000+i*1000+j for i in range(report['groups']) for j in (0,1,2,10,11,12)}
    good=good and not (eval_seeds & diag_seeds or eval_seeds & fit_seeds or diag_seeds & fit_seeds)
    for methods in report['traces'].values():
        for tr in methods.values():
            idx,f=robust_select(tr['records']); good=good and idx==tr['selected'] and f==tr['front'] and tr['budget']['sampled']==9*(1+2*report['rounds']) and tr['budget']['forward']+tr['budget']['adjoint']==2*report['rounds']
            for r in tr['records']:
                obj=objectives(r['rows']); worst=min(np.mean([v['iou'] for v in r['rows'] if v['regime']==g]) for g in REGIMES); good=good and np.allclose(r['objectives'],[*obj,worst]) and r['strict']==sum(v['strict'] for v in r['rows']) and r['passed']==sum(v['passed'] for v in r['rows']) and r['perimeter']<=tr['perimeter_cap']
    return dict(verified=bool(good),rows=len(report['rows']),candidates=report['diagnostic']['n'])

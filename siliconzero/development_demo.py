"""Independent synthetic layouts; matched sampled budgets and uncertainty stress test."""
import json
from pathlib import Path
from dataclasses import replace,asdict
import numpy as np
from .development import Development,DevelopmentTrial,DevelopmentInverse,sensitivities,calibrate_uncertainty,PARAMETERS,SENSITIVITIES
from .chemical_adjoint import Ramp,ChemicalSolver,RampTrial,robust_select
from .chemical_demo import KIN,robust_record
from .reaction_demo import summary
from .recovery_demo import REGIMES
from .science import generate_designs,grouped_bootstrap
from .topology_inverse import config_at,settings_at,scaled_noise,upsample
from .stochastic_inverse import ensemble
from .inverse import MaskGrid,mask_audit
from .continuous import Setpoints
from .reaction import Kinetics
from . import __version__
BASE=(1.6,373.15,373.15,60.,60.)
METHODS=('threshold','development-fixed','recipe','joint')

def calibration(root):
    old=json.loads((Path(root)/'mvp15/calibration.json').read_text()); initial=Kinetics(**old['initial']); results={}
    def decode(e): return dict(**{k:np.asarray(e[k]) for k in ('exposure','measured','clean')},pitch=e['pitch'],sigma=e['sigma'],seconds=e['seconds'],ramp=Ramp(**e['ramp']))
    for key in ('uniform','training'):
        k,info=calibrate_uncertainty([decode(e) for e in old[key]],initial); preds=[]
        for e0 in old['holdout']:
            e=decode(e0); m,j=sensitivities(e['exposure'],e['pitch'],replace(k,seconds=e['seconds']),e['ramp'],PARAMETERS); j=j.reshape(5,-1).T*np.array([getattr(k,p) for p in PARAMETERS]); cov=info['covariance']; std=None if cov is None else np.sqrt(np.maximum(0,np.einsum('ij,jk,ik->i',j,np.asarray(cov),j))).reshape(m.shape); preds.append(dict(rmse=float(np.sqrt(np.mean((m-e['clean'])**2))),mean_prediction_sd=None if std is None else float(std.mean()),pointwise_clean_coverage=None if std is None else float(np.mean(abs(m-e['clean'])<=1.96*std))))
        results[key]=dict(fit=asdict(k),diagnostics=info,holdout=preds)
    # Local sensitivity on an independent deterministic patterned exposure.
    a=np.full((24,24),.12); a[6:18,9:15]=.8; m,j=sensitivities(a,10,KIN,Ramp()); scales=[getattr(KIN,p) for p in PARAMETERS]+[10,10,10,.1]
    return dict(source='MVP 1.5 synthetic same-model observations; known independent Gaussian SD',results=results,sensitivity={p:float(np.sqrt(np.mean((v*s)**2))) for p,v,s in zip(SENSITIVITIES,j,scales)},sensitivity_scales=dict(zip(SENSITIVITIES,scales)))

def uncertain_kin(seed,seconds,cov):
    # A conditional synthetic stress distribution around the inherited nominal rates.
    # Cap log shifts to log(2) to keep the model inside a practical domain.
    delta=np.random.default_rng(seed+87000000).multivariate_normal(np.zeros(5),cov); delta=np.clip(delta,-np.log(2),np.log(2))
    return replace(KIN,seconds=seconds,**{p:getattr(KIN,p)*np.exp(d) for p,d in zip(PARAMETERS,delta)})

def assess(t,m,recipe,seed,reg,cov,method='development-fixed',etch=(0,1,2),arrays=False):
    dose,a,b,sec,dev=recipe; kin=uncertain_kin(seed,sec,cov); args=dict(kinetics=kin,ramp=Ramp(a,b)); cls=RampTrial if method=='threshold' else DevelopmentTrial
    if cls is DevelopmentTrial: args['development']=Development(seconds=dev)
    trial=cls(t,m,seed,REGIMES[reg],**args); rows=trial.assess(Setpoints(dose),etch,arrays=arrays)
    if arrays and cls is DevelopmentTrial:
        for row in rows: row['arrays']['thickness']=trial.last_thickness; row['arrays']['deprotected']=trial.last_chem
    return rows

def fit(t,m,seed,method,cov,rounds):
    grid=MaskGrid(t.shape,4); initial=grid.initial(m); p=initial.copy(); cap=2*mask_audit(m,4)['perimeter_pixel_edges']; records=[]; states=[]; counts=dict(sampled=0,forward=0,adjoint=0)
    cfg=config_at(10); rs=tuple(ensemble(cfg,seed+10+i,1,scaled_noise(REGIMES[r],10))[0] for i,r in enumerate(REGIMES))
    def evaluate(q,recipe):
        rows=[dict(regime=r,**v) for i,r in enumerate(REGIMES) for v in assess(t,grid.binary(q),recipe,seed+i,r,cov)]; counts['sampled']+=len(rows)
        for e in range(3): records.append(dict(etch=e,**robust_record([v for v in rows if v['etch']==e],recipe,q,grid))); states.append(q.copy())
    def prob(recipe):
        d,a,b,s,v=recipe; return DevelopmentInverse(t,grid,rs,control=Setpoints(d),config=cfg,settings=settings_at(10),kin=replace(KIN,seconds=s),ramp=Ramp(a,b),development=Development(seconds=v))
    evaluate(p,BASE)
    for j in range(rounds):
        i,_=robust_select(records); p=states[i]; d,a,b,s,v=records[i]['recipe']; sign=1 if j%2==0 else -1
        process=(float(np.clip(d-sign*.12,.65,1.6)),float(np.clip(a+sign*4,350,400)),float(np.clip(b+sign*4,350,400)),s,float(np.clip(v+sign*8,30,100)))
        evaluate(p,process)
        if method=='joint':
            _,g=prob((d,a,b,s,v)).value_grad(p); counts['forward']+=1; counts['adjoint']+=1; q=p.copy(); changed=0
            for ix in np.argsort((g*(1-2*p)).ravel()):
                if g.ravel()[ix]*(1-2*p.ravel()[ix])>=0: break
                z=q.copy(); z.ravel()[ix]=1-z.ravel()[ix]
                if z.any() and mask_audit(grid.binary(z),4)['perimeter_pixel_edges']<=cap: q=z; changed+=1
                if changed==4: break
            evaluate(q,(d,a,b,s,v))
        else:
            options=[(d,a,b,s,float(np.clip(v-sign*10,30,100))),(float(np.clip(d-sign*.1,.65,1.6)),a,b,float(np.clip(s+sign*10,30,90)),v)]
            best=min(options,key=lambda r:prob(r).value_grad(p,gradient=False)[0]); counts['forward']+=2; evaluate(p,best)
    i,front=robust_select(records); return grid.binary(states[i]),records[i],dict(records=records,selected=i,front=front,budget=counts,perimeter_cap=cap,changed_tiles=int(np.sum(states[i]!=initial)))

def diagnostic_summary(diag):
    rows=[r for d in diag for r in d['candidates']]; return dict(n=len(rows),passed=sum(r['passed'] for r in rows),strict=sum(r['strict'] for r in rows),max_iou=max(r['iou'] for r in rows),by={m+'|'+g:dict(scenarios=len(a),any_strict=sum(any(r['strict'] for r in d['candidates']) for d in a),mean_best=float(np.mean([max(r['iou'] for r in d['candidates']) for d in a]))) for m in ('development-fixed','joint') for g in REGIMES for a in [[d for d in diag if d['method']==m and d['regime']==g]]})

def run(root='results',groups=10,trials=4,rounds=3):
    if not 6<=groups<=24 or not 2<=trials<=16 or not 1<=rounds<=12: raise ValueError('budget')
    root=Path(root); out=root/'mvp16'; out.mkdir(exist_ok=True); arr,manifest=generate_designs(groups,160641); manifest=[r for r in manifest if r['sample'].endswith('_t0')]; old=set()
    for v,f in [('09','manifest.json'),('12','manifest.json'),('13','resist.json'),('14','reaction.json'),('15','chemical.json')]:
        p=root/f'mvp{v}'/f; data=json.loads(p.read_text()); old.update(r['sha256'] for r in (data if isinstance(data,list) else data['manifest']))
    if old.intersection(r['sha256'] for r in manifest): raise ValueError('duplicate target')
    cal=calibration(root); cov=np.asarray(cal['results']['training']['diagnostics']['covariance']); (out/'calibration.json').write_text(json.dumps(cal,allow_nan=False)+'\n'); rows=[]; diag=[]; traces={}; arrays={}; frames={}
    for i,r in enumerate(manifest):
        sid=r['sample'].replace('sz09','sz16'); t0=arr[r['sample']]; g=MaskGrid((64,64),2); t=upsample(t0,2); m=upsample(g.binary(g.initial(t0)),2); arrays[sid+'_target']=t; traces[sid]={}; variants={x:(m,dict(recipe=BASE,etch=1)) for x in METHODS[:2]}
        for method in METHODS[2:]:
            mm,rec,tr=fit(t,m,16000000+i*1000,method,cov,rounds); variants[method]=(mm,rec); traces[sid][method]=tr
        for method,(mm,rec) in variants.items():
            arrays[sid+'_'+method]=mm
            for gi,reg in enumerate(REGIMES):
                for j in range(trials):
                    seed=26000000+i*10000+gi*1000+j; v=assess(t,mm,rec['recipe'],seed,reg,cov,method,(rec['etch'],),arrays=j==0)[0]; a=v.pop('arrays',None); rows.append(dict(sample=sid,method=method,regime=reg,pitch=10,trial=j,seed=seed,recipe=list(rec['recipe']),**v))
                    if a is not None:
                        frames[sid+'|'+reg+'|'+method]=dict(target=t.astype(int).tolist(),mask=mm.astype(int).tolist(),printed=a['printed'].astype(int).tolist(),thickness=None if 'thickness' not in a else np.round(a['thickness'],3).tolist(),metrics=v)
                if method in ('development-fixed','joint'):
                    seed=36000000+i*10000+gi*1000; candidates=[]
                    for d in (1.05,1.3,1.6):
                        for v in (45.,60.,75.):
                            recipe=(d,*rec['recipe'][1:4],v); candidates.extend(dict(recipe=recipe,**x) for x in assess(t,mm,recipe,seed,reg,cov))
                    diag.append(dict(sample=sid,method=method,regime=reg,seed=seed,candidates=candidates))
        print('completed',sid,flush=True)
    paired={}
    for reg in REGIMES:
        lookup={(r['sample'],r['trial'],r['method']):r['iou'] for r in rows if r['regime']==reg}; paired[reg]=grouped_bootstrap([[lookup[s,j,'joint']-lookup[s,j,'recipe'] for j in range(trials)] for s in traces])
    report=dict(version=__version__,external_validation=False,groups=groups,trials=trials,rounds=rounds,manifest=manifest,layouts=list(traces),summary=summary(rows),paired=paired,calibration=cal,rows=rows,traces=traces,diagnostic=diagnostic_summary(diag),uncertainty='synthetic log-rate covariance around nominal kinetics, clipped at factor two, paired across methods')
    for name,d in [('development.json',report),('summary.json',{k:v for k,v in report.items() if k not in ('rows','traces')}),('candidates.json',diag),('gallery.json',frames)]: (out/name).write_text(json.dumps(d,allow_nan=False,separators=(',',':'))+'\n')
    np.savez_compressed(out/'masks.npz',**arrays); return report

def audit(report,diag):
    good=summary(report['rows'])==report['summary'] and diagnostic_summary(diag)==report['diagnostic'] and all(len(d['candidates'])==27 for d in diag)
    e={r['seed'] for r in report['rows']}; d={r['seed'] for r in diag}; f={16000000+i*1000+j for i in range(report['groups']) for j in (0,1,2,10,11,12)}; good=good and not (e&d or e&f or d&f)
    for methods in report['traces'].values():
        for tr in methods.values():
            i,front=robust_select(tr['records']); good=good and i==tr['selected'] and front==tr['front'] and tr['budget']['sampled']==9*(1+2*report['rounds']) and tr['budget']['forward']+tr['budget']['adjoint']==2*report['rounds'] and all(r['perimeter']<=tr['perimeter_cap'] for r in tr['records'])
    return dict(verified=bool(good),rows=len(report['rows']),candidates=report['diagnostic']['n'])

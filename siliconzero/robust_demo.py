"""Executed synthetic comparison: paired held-out trials; no external validation."""
import argparse, json, time, hashlib
from pathlib import Path
from dataclasses import asdict
import numpy as np
import torch
from . import __version__
from .robust import (HistoryEnv,Sensor,RiskPPO,train,seed_for,randomized,coarse,RiskConfig)
from .learning import load_policy
from .learning_demo import fixed,feedback
from .stochastic_demo import MILD,STRESS
from .stochastic import NoiseConfig
from .datasets import Dataset,design_split
from .risk import summarize,lower_cvar,paired_stratified_bootstrap

REGIMES={'mild':(MILD,Sensor()),'stress':(STRESS,Sensor(1.8,.05)), 'ood':(NoiseConfig(focus_sd_nm=110,dose_log_sd=.10,overlay_sd_nm=13,spatial_dose_log_sd=.08,threshold_log_sd=.09,photons_per_unit=60,metrology_ratio_sd=.08),Sensor(2.3,.08))}

def rollout(e,policy,seed,noise,sensor):
    o=e.reset(seed,noise,sensor); actions=[]
    while o.stage!=2:
        a=int(policy(o)); actions.append(a); o,r,done,info=e.step(a)
    return dict(seed=seed,actions=actions,reward=r,**info)

def eval_policy(envs,policy,partition,trials,regimes=REGIMES):
    rows=[]
    for name,(noise,sensor) in regimes.items():
        for j,(sid,e) in enumerate(envs):
            r=[rollout(e,policy,seed_for(partition,0,i,j),noise,sensor) for i in range(trials)]
            s=summarize([x['iou'] for x in r],np.array([x['passed'] for x in r],bool)); s['mean_defects']=float(np.mean([x['defects'] for x in r])); s['topology_free']=float(np.mean([x['defects']==0 for x in r])); s['mean_reward']=float(np.mean([x['reward'] for x in r])); rows.append(dict(regime=name,sample=sid,summary=s,trials=r))
    return rows

def aggregate(rows):
    out={}
    for name in dict.fromkeys(r['regime'] for r in rows):
        s=[r['summary'] for r in rows if r['regime']==name]
        out[name]={k:float(np.mean([x[k] for x in s])) for k in ('mean_iou','lower_cvar_iou','mean_defects','topology_free','mean_reward')}
        out[name].update(trials=sum(x['trials'] for x in s),accepted=sum(x['accepted'] for x in s),worst_iou=min(x['worst_iou'] for x in s))
    return out

def control_features(o):
    # Conventional low-dimensional features of the same observable data.
    t,m,z=o.history; diff=z-t
    return np.r_[1., o.base.vector(), t.mean(),m.mean(),z.mean(), np.abs(diff).mean(),np.maximum(diff,0).mean(),np.maximum(-diff,0).mean(),np.std(diff),diff.reshape(2,4,2,4).mean(axis=(1,3)).ravel()]

class RidgeController:
    def __init__(self,w,dose): self.w=np.asarray(w); self.dose=dose
    def __call__(self,o): return self.dose if o.stage==0 else int(np.argmax(control_features(o)@self.w))

def fit_ridge(envs,trials=8,seed=810):
    # Offline enumeration on TRAIN only, privileged outcomes used as labels, not inputs.
    rng=np.random.default_rng(seed); X=[]; Y=[]; calls=0
    for j,(_,e) in enumerate(envs):
        for i in range(trials):
            noise,sensor=randomized(rng); s=seed_for('baseline',seed,i,j)
            for a in range(5):
                scores=[]; feature=None
                for b in range(3):
                    e.reset(s,noise,sensor); o,_,_,_=e.step(a); f=control_features(o)
                    if feature is None: feature=f
                    else: np.testing.assert_array_equal(feature,f)
                    _,r,_,info=e.step(b); calls+=1
                    scores.append(info['iou']-.18*(info['defects']>0)+.2*info['passed'])
                X.append(feature); Y.append(scores)
    X=np.array(X); Y=np.array(Y); w=np.linalg.solve(X.T@X+np.eye(X.shape[1])*.1,X.T@Y)
    return w,calls

def run(root,episodes=384,trials=24,seeds=(81,82,83)):
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    root=Path(root); out=root/'mvp08'; out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((root/'mvp05/manifest.json').read_text()); ds=Dataset(root/'mvp05/synthetic-fixtures',manifest); ds.verify(); split=design_split(manifest)
    with np.load(root/'mvp07/masks.npz',allow_pickle=False) as f: masks={k:f[k] for k in f.files}
    def envs(part,mask='adam'):
        rr=[]
        for sid in split[part]['samples']:
            t=ds.load(sid)['target']; np.testing.assert_array_equal(t,masks[sid+'_target']); rr.append((sid,HistoryEnv(t,masks[f'{sid}_{mask}_42'])))
        return rr
    tr,va,te=(envs(p) for p in ('train','validation','test'))
    reg_val={k:REGIMES[k] for k in ('mild','stress')}
    def val(policy):
        a=aggregate(eval_policy(va,policy,'validation',6,reg_val)); score=np.mean([v['mean_iou']-.18*(1-v['topology_free'])+.2*v['accepted']/v['trials'] for v in a.values()]); return float(score),a
    # Both fixed and ridge dose selected on validation only, same utility.
    candidates=[]
    for a in range(5):
        for b in range(3):
            p=lambda o,a=a,b=b:a if o.stage==0 else b; s,v=val(p); candidates.append(dict(dose=a,etch=b,score=s,validation=v))
    best=max(candidates,key=lambda x:x['score']); w,calls=fit_ridge(tr); ridge=[]
    for a in range(5):
        s,v=val(RidgeController(w,a)); ridge.append(dict(dose=a,score=s,validation=v))
    br=max(ridge,key=lambda x:x['score']); np.savez_compressed(out/'ridge.npz',weights=w,dose=br['dose']); print('baselines',best['dose'],best['etch'],br['dose'],flush=True)
    policies=[('initial-fixed',None,lambda o:fixed(4,1)(o.base)),('adam-fixed',None,lambda o:fixed(4,1)(o.base)),('validation-fixed',None,lambda o:fixed(best['dose'],best['etch'])(o.base)),('feedback',None,lambda o:feedback(o.base)),('ridge',None,RidgeController(w,br['dose']))]
    for s in (71,72,73):
        p,_=load_policy(root/'mvp07'/f'ppo-{s}.pt'); policies.append(('legacy-ppo',s,lambda o,p=p:p(o.base)))
    training=[]
    for name,robust,curr in [('history-ppo',False,True),('risk-ppo',True,True),('risk-no-curriculum',True,False)]:
        for s in seeds:
            path=out/f'{name}-{s}.pt'; start=time.perf_counter()
            # Exercise complete resumption with a non-aligned partial batch.
            _,partial=train(tr,s,episodes,robust,curr,stop=episodes//2+1,path=path)
            agent,session=train(tr,s,episodes,robust,curr,resume=path,path=path)
            restored,session2=RiskPPO.load(path); assert session==session2
            policy=lambda o,a=restored:a.act(o)[0]
            training.append(dict(method=name,seed=s,session=session,validation=val(policy)[1],updates=agent.updates,seconds=time.perf_counter()-start,checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
            policies.append((name,s,policy)); print('trained',name,s,session['trace'][-1],flush=True)
    results=[]
    for name,s,p in policies:
        rr=eval_policy(envs('test','initial') if name=='initial-fixed' else te,p,'test',trials)
        results.append(dict(method=name,seed=s,summary=aggregate(rr),results=rr)); print('test',name,s,results[-1]['summary'],flush=True)
    combined={}
    for name in dict.fromkeys(r['method'] for r in results):
        group=[r for r in results if r['method']==name]; combined[name]={}
        for reg in REGIMES:
            ss=[r['summary'][reg] for r in group]; combined[name][reg]={k:float(np.mean([x[k] for x in ss])) for k in ('mean_iou','lower_cvar_iou','mean_defects','topology_free','mean_reward')}; combined[name][reg].update(accepted=sum(x['accepted'] for x in ss),trials=sum(x['trials'] for x in ss),worst_iou=min(x['worst_iou'] for x in ss))
    # Paired trial bootstrap averages policies first; conditional on fixed design/seed set.
    comparisons={}
    for name in ('risk-ppo','risk-no-curriculum','history-ppo','ridge'):
        comparisons[name]={}
        for reg in REGIMES:
            def mat(method):
                return np.mean([[[t['iou'] for t in row['trials']] for row in r['results'] if row['regime']==reg] for r in results if r['method']==method],axis=0)
            comparisons[name][reg]=paired_stratified_bootstrap(mat(name)-mat('adam-fixed'),seed=8801)
    return dict(version=__version__,external_validation=False,source=manifest['source'],split=split,episodes=episodes,seeds=list(seeds),trials_per_layout_regime=trials,torch=str(torch.__version__),noise_regimes={k:dict(noise=asdict(v[0]),sensor=asdict(v[1])) for k,v in REGIMES.items()},risk=asdict(RiskConfig()),training=training,fixed_candidates=candidates,selected_fixed=best,ridge_candidates=ridge,selected_ridge=br,ridge_training_rollouts=calls,results=results,summary=combined,paired_comparisons=comparisons,notes='Synthetic data only. Test seeds new to MVP08 but same two design groups as MVP07; not pristine designs. OOD regime outside selected training ranges. Inference checkpoints from MVP07 compared without retraining; all new policies use same episode budget, not compute. Ridge uses extra enumerated training simulations. Pooled acceptance counts across policies are not independent binomial trials. CVaR evaluation uses lower 10%; training uses lower 20%.')

def main():
    p=argparse.ArgumentParser(); p.add_argument('--results',type=Path,default=Path('results')); p.add_argument('--episodes',type=int,default=384); p.add_argument('--trials',type=int,default=24); a=p.parse_args()
    if a.episodes<8 or a.trials<2: p.error('Need >=8 episodes and >=2 trials')
    r=run(a.results,a.episodes,a.trials); out=a.results/'mvp08'; (out/'robust.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n'); (out/'summary.json').write_text(json.dumps(r['summary'],indent=2)+'\n')
if __name__=='__main__': main()

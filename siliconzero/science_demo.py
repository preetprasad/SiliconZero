"""Run MVP09. All evidence is synthetic; no external claims."""
import argparse, json, time, platform, hashlib
from pathlib import Path
from itertools import product
from dataclasses import asdict
import numpy as np
import torch
from .science import (generate_designs,verify_designs,digest,fresh_seed,AblatedEnv,rollout,fixed,collapse,grouped_bootstrap,fit_model,ModelController,utility,Ledger)
from .robust import RiskPPO, randomized
from .robust_demo import REGIMES
from .learning_demo import feedback
from .learning import load_policy
from .risk import lower_cvar,wilson
from .inverse import InverseProblem,MaskGrid,Objective
from .budget import equal_budget
from .contracts import Disturbance
from .stochastic_demo import SETTINGS


def train(envs,seed,episodes,robust):
    # A common randomised schedule, prefix-matched across budgets and ablations.
    agent=RiskPPO(seed,robust); rng=np.random.default_rng(seed+99000); trace=[]; ledger=Ledger(episodes)
    for i in range(episodes):
        noise,sensor=randomized(rng); j=int(rng.integers(len(envs))); _,e=envs[j]; ledger.charge()
        o=e.reset(fresh_seed('train',seed,i,j),noise,sensor); steps=[]
        while o.stage!=2:
            a,lp,v=agent.act(o,True); steps.append((o,a,lp,v)); o,r,_,info=e.step(a)
        agent.add_episode(steps,r,info)
        if (i+1)%32==0 or i+1==episodes: trace.append(dict(episode=i+1,**agent.learn()))
    return agent,trace,ledger.used


def summarize(rows):
    # Equal group sizes, average CVaR within tile & policy seed. Aggregate counts descriptive.
    x=np.array([r['iou'] for r in rows]); a=np.array([r['passed'] for r in rows]); d=np.array([r['defects'] for r in rows]); groups={}
    for r in rows: groups.setdefault((r['sample'],r.get('policy_seed')),[]).append(r)
    return dict(trials=len(rows),accepted=int(a.sum()),mean_iou=float(x.mean()),lower_cvar=float(np.mean([lower_cvar([r['iou'] for r in g]) for g in groups.values()])),worst_iou=float(x.min()),mean_defects=float(d.mean()),topology_free=float((d==0).mean()))


def evaluate(envs,policy,partition,trials,policy_seed=None,regimes=REGIMES):
    rows=[]
    for reg,(noise,sensor) in regimes.items():
        for j,(sid,e) in enumerate(envs):
            for i in range(trials):
                r=rollout(e,policy,fresh_seed(partition,0,i,j),noise,sensor); rows.append(dict(sample=sid,regime=reg,trial=i,policy_seed=policy_seed,**r))
    return rows


def oracle(envs,trials):
    # Diagnostic only: selects recipe with hindsight after seeing true outcomes.
    rows=[]; ledger=Ledger(len(envs)*trials*len(REGIMES)*15)
    for reg,(noise,sensor) in REGIMES.items():
        for j,(sid,e) in enumerate(envs):
            for i in range(trials):
                seed=fresh_seed('test',0,i,j); candidates=[rollout(e,fixed(a,b),seed,noise,sensor,ledger) for a,b in product(range(5),range(3))]
                best=max(candidates,key=lambda r:(r['passed'],r['defects']==0,r['iou'])); rows.append(dict(sample=sid,regime=reg,trial=i,**best,max_iou=max(r['iou'] for r in candidates),recipes_passing=sum(r['passed'] for r in candidates),candidates=candidates))
    return rows,ledger.used


def run(root,groups=24,low=120,high=480,trials=12,seeds=(91,92,93)):
    if not 0<low<high or high%15 or trials<2: raise ValueError('Require 0 < low < high divisible by 15 for model; trials >=2')
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True); root=Path(root); out=root/'mvp09'; out.mkdir(exist_ok=True,parents=True)
    targets,manifest=generate_designs(groups); prior=[]
    with np.load(root/'mvp07/masks.npz',allow_pickle=False) as f: prior=[digest(f[k]) for k in f.files if k.endswith('_target')]
    split=verify_designs(targets,manifest,prior); masks={}; mask_trace={}; corners=tuple(Disturbance(f,d) for f,d in product((-120,0,120),(.85,1,1.15)))
    for sid,t in targets.items():
        g=MaskGrid(t.shape,2); problem=InverseProblem(t,g,SETTINGS,corners=corners,dose=1.6,objective=Objective(slope=18,tv=.01,binary=.01,risk=15)); p,trace=equal_budget(problem,'adam',40,42)
        masks[sid]=g.binary(p); mask_trace[sid]=dict(units=trace['units'],mask_sha256=digest(masks[sid]),best_loss=trace['best_loss'])
    np.savez_compressed(out/'designs.npz',**{f'{k}_target':v for k,v in targets.items()},**{f'{k}_mask':v for k,v in masks.items()}); (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n'); print('generated',len(targets),'tiles',flush=True)
    def envs(part,mode='full',initial=False): return [(r['sample'],AblatedEnv(targets[r['sample']],targets[r['sample']] if initial else masks[r['sample']],mode)) for r in manifest if r['partition']==part]
    te=envs('test'); va=envs('validation'); valregs={k:REGIMES[k] for k in ('mild','stress')}; val_trials=4; val_calls=0
    def score(p):
        nonlocal val_calls
        rows=evaluate(va,p,'validation',val_trials,regimes=valregs); val_calls+=len(rows); return float(np.mean([utility(r) for r in rows]))
    candidates=[dict(dose=a,etch=b,score=score(fixed(a,b))) for a,b in product(range(5),range(3))]; best=max(candidates,key=lambda r:r['score']); print('fixed selected',best,flush=True)
    policies=[('initial-fixed',None,fixed(4,1),'full',True),('adam-fixed',None,fixed(4,1),'full',False),('validation-fixed',None,fixed(best['dose'],best['etch']),'full',False),('feedback',None,lambda o:feedback(o.base),'full',False)]
    # Existing trained policies evaluated without tuning on new designs.
    for s in (81,82,83):
        a,_=RiskPPO.load(root/'mvp08'/f'risk-ppo-{s}.pt'); policies.append(('archived-risk',s,lambda o,a=a:a.act(o)[0],'full',False))
    training=[]
    for name,n,mode,robust in [('risk-low',low,'full',True),('risk-high',high,'full',True),('no-metrology',high,'no-metrology',True),('coarse',high,'coarse',True),('legacy-reward',high,'full',False)]:
        for seed in seeds:
            start=time.perf_counter(); a,trace,calls=train(envs('train',mode),seed,n,robust); path=out/f'{name}-{seed}.pt'; a.save(path,dict(mode=mode,episodes=n,trace=trace,manifest_sha256=hashlib.sha256((out/'manifest.json').read_bytes()).hexdigest(),inference_only=True)); b,_=RiskPPO.load(path)
            training.append(dict(method=name,seed=seed,rollouts=calls,updates=a.updates,seconds=time.perf_counter()-start,trace=trace,checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest())); policies.append((name,seed,lambda o,b=b:b.act(o)[0],mode,False)); print('trained',name,seed,flush=True)
    model=[]
    for seed in seeds:
        start=time.perf_counter(); w,calls=fit_model(envs('train'),high,seed); scores=[score(ModelController(w,a)) for a in range(5)]; a=int(np.argmax(scores)); np.savez_compressed(out/f'model-{seed}.npz',weights=w,dose=a); model.append(dict(seed=seed,rollouts=calls,validation_scores=scores,selected_dose=a,seconds=time.perf_counter()-start)); policies.append(('model',seed,ModelController(w,a),'full',False)); print('model',seed,a,flush=True)
    # Deployable exhaustive per-layout nominal planner, uses target and assumed quiet model only.
    from .robust import Sensor
    from .stochastic import NoiseConfig
    plans={}; plan_ledger=Ledger(len(te)*15)
    for j,(sid,e) in enumerate(te):
        c=[rollout(e,fixed(a,b),fresh_seed('model',999,0,j),NoiseConfig(),Sensor(1.5,0),plan_ledger) for a,b in product(range(5),range(3))]; plans[sid]=max(c,key=utility)['actions']
    results=[]; audits=[]
    for name,seed,p,mode,initial in policies:
        rr=evaluate(envs('test',mode,initial),p,'test',trials,seed); results.extend(dict(method=name,**r) for r in rr); audits.append(dict(method=name,seed=seed,**collapse(rr))); print('evaluated',name,seed,flush=True)
    for j,(sid,e) in enumerate(te):
        # Preserve the same layout-specific test seed as all other controllers.
        for reg,(noise,sensor) in REGIMES.items():
            for i in range(trials):
                r=rollout(e,fixed(*plans[sid]),fresh_seed('test',0,i,j),noise,sensor); results.append(dict(method='nominal-exhaustive',sample=sid,regime=reg,trial=i,policy_seed=None,**r))
    audits.append(dict(method='nominal-exhaustive',seed=None,**collapse([r for r in results if r['method']=='nominal-exhaustive'])))
    upper,oracle_calls=oracle(te,trials); print('oracle completed',oracle_calls,flush=True)
    summary={name:{reg:summarize([r for r in results if r['method']==name and r['regime']==reg]) for reg in REGIMES} for name in dict.fromkeys(r['method'] for r in results)}
    upper_summary={reg:dict(**summarize([r for r in upper if r['regime']==reg]),any_recipe_pass=sum(r['recipes_passing']>0 for r in upper if r['regime']==reg),mean_max_iou=float(np.mean([r['max_iou'] for r in upper if r['regime']==reg]))) for reg in REGIMES}
    # Bootstrap original design groups; average repeated policy seeds before pairing.
    comparisons={}; design_map={r['sample']:r['design'] for r in manifest}; testgroups=split['test']
    for name in ('risk-low','risk-high','no-metrology','coarse','legacy-reward','model','nominal-exhaustive'):
        comparisons[name]={}
        for reg in REGIMES:
            def mat(method):
                by={}
                for r in results:
                    if r['method']==method and r['regime']==reg: by.setdefault((r['sample'],r['trial']),[]).append(r['iou'])
                return np.array([[np.mean(by[s,i]) for s in sorted(k for k,v in design_map.items() if v==g) for i in range(trials)] for g in testgroups])
            comparisons[name][reg]=grouped_bootstrap(mat(name)-mat('adam-fixed'))
    report=dict(external_validation=False,source='fresh procedural synthetic layouts, not LithoBench',split=split,manifest=manifest,mask_generation=mask_trace,training=training,model=model,validation_candidates=candidates,validation_rollouts=val_calls,selected_fixed=best,nominal_plans=plans,nominal_planning_rollouts=plan_ledger.used,oracle_rollouts=oracle_calls,oracle_summary=upper_summary,summary=summary,policy_audits=audits,paired_design_bootstrap=comparisons,results=results,oracle=upper,config=dict(groups=groups,low=low,high=high,trials=trials,seeds=list(seeds),regimes={k:dict(noise=asdict(v[0]),sensor=asdict(v[1])) for k,v in REGIMES.items()},python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__),notes='Same per-target mask preparation across policies except initial-fixed. Equal training fabrication rollouts for high-budget PPO and supervised model, not equal information or wall time; model repeats 15 recipes per scenario. Model and validation fixed use additional validation calls; nominal planner uses 15 quiet-model test-time calls per target. Oracle uses privileged true outcomes and is not deployable. Group bootstrap resamples synthetic groups and paired trials conditional on policy seeds; not physical uncertainty. No curriculum in scaling/ablation runs to preserve prefix schedule.')
    (out/'science.json').write_text(json.dumps(report,allow_nan=False,separators=(',',':'))+'\n'); (out/'summary.json').write_text(json.dumps({k:report[k] for k in ('summary','oracle_summary','paired_design_bootstrap','policy_audits','config')},indent=2)+'\n'); return report


def main():
    p=argparse.ArgumentParser(); p.add_argument('--results',type=Path,default=Path('results')); p.add_argument('--groups',type=int,default=24); p.add_argument('--low',type=int,default=120); p.add_argument('--high',type=int,default=480); p.add_argument('--trials',type=int,default=12); a=p.parse_args(); run(a.results,a.groups,a.low,a.high,a.trials)
if __name__=='__main__': main()

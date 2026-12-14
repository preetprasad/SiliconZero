"""Reproducible CPU training with held-out design and seed partitions."""
import argparse, hashlib, json, sys, time
from pathlib import Path
from itertools import product
import numpy as np
import torch
from . import __version__
from .datasets import Dataset, design_split
from .learning import ManufacturingEnv, DQN, PPO, Tabular, checkpoint, load_policy, seed_for
from .stochastic import NoiseConfig
from .stochastic_demo import MILD, STRESS, SETTINGS
from .risk import summarize
from .inverse import MaskGrid, Objective, InverseProblem
from .budget import equal_budget
from .contracts import Disturbance
REGIMES={'mild':MILD,'stress':STRESS}
def curriculum(i,n,rng):
    if i<n//4: return 'quiet',NoiseConfig()
    if i<n//2: return 'mild',MILD
    name='stress' if rng.random()<.5 else 'mild'; return name,REGIMES[name]
def rollout(env,policy,seed,noise):
    o=env.reset(seed,noise); actions=[]
    while o.stage!=2:
        a=policy(o); actions.append(a); o,r,done,info=env.step(a)
    return dict(seed=seed,actions=actions,reward=r,**info)
def train(method,envs,seed,episodes):
    agent={'dqn':DQN,'ppo':PPO,'tabular':Tabular}[method](seed); rng=np.random.default_rng(seed+100000); trace=[]; batch=[]; losses=[]; regimes={}
    for i in range(episodes):
        name,noise=curriculum(i,episodes,rng); regimes[name]=regimes.get(name,0)+1
        j=int(rng.integers(len(envs))); env=envs[j]; o=env.reset(seed_for('train',seed,i,j),noise); steps=[]
        epsilon=.9*(1-i/max(1,episodes-1))+.05
        while o.stage!=2:
            if method=='ppo': a,lp,v=agent.act(o,True); steps.append((o,a,lp,v))
            else: a=agent.act(o,epsilon)
            n,r,done,info=env.step(a)
            if method=='dqn':
                agent.replay.add(o,a,r,n,done); loss=agent.learn()
                if loss is not None: losses.append(loss)
            elif method=='tabular': agent.update(o,a,r,n,done)
            o=n
        if method=='ppo':
            agent.add_episode(steps,r)
            if (i+1)%32==0 or i+1==episodes: losses.append(agent.learn())
        batch.append((r,info['iou'],info['passed']))
        if (i+1)%100==0 or i+1==episodes:
            a=np.array(batch); trace.append(dict(episode=i+1,reward=float(a[:,0].mean()),iou=float(a[:,1].mean()),acceptance=float(a[:,2].mean()),loss=float(np.mean(losses)) if losses else None)); batch=[]; losses=[]
    return agent,dict(trace=trace,regimes=regimes,updates=getattr(agent,'updates',episodes*2))
def get_policy(agent): return (lambda o:agent.act(o)[0]) if isinstance(agent,PPO) else (lambda o:agent.act(o))
def evaluate(envs,policy,partition,trials):
    out=[]
    for name,noise in REGIMES.items():
        for j,(sid,env) in enumerate(envs):
            rows=[rollout(env,policy,seed_for(partition,0,i,j),noise) for i in range(trials)]
            out.append(dict(regime=name,sample=sid,summary=summarize([r['iou'] for r in rows],np.array([r['passed'] for r in rows],bool)),mean_reward=float(np.mean([r['reward'] for r in rows])),mean_defects=float(np.mean([r['defects'] for r in rows])),trials=rows))
    return out
def aggregate(rows):
    out={}
    for name in REGIMES:
        rr=[r for r in rows if r['regime']==name]; s=[r['summary'] for r in rr]
        out[name]=dict(trials=sum(x['trials'] for x in s),accepted=sum(x['accepted'] for x in s),mean_iou=float(np.mean([x['mean_iou'] for x in s])),lower_cvar_iou=float(np.mean([x['lower_cvar_iou'] for x in s])),worst_iou=min(x['worst_iou'] for x in s),mean_reward=float(np.mean([r['mean_reward'] for r in rr])),mean_defects=float(np.mean([r['mean_defects'] for r in rr])))
    return out
def fixed(a,b): return lambda o:a if o.stage==0 else b
def feedback(o): return 4 if o.stage==0 else 2 if o.area<=1 else 0 if o.area>=5 else 1
def run(root,episodes=800,trials=48,seeds=(71,72,73)):
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    root=Path(root); out=root/'mvp07'; out.mkdir(parents=True,exist_ok=True); prior=root/'mvp05'; manifest=json.loads((prior/'manifest.json').read_text()); ds=Dataset(prior/'synthetic-fixtures',manifest); ds.verify(); split=design_split(manifest)
    masks={}; mask_reports={}; corners=tuple(Disturbance(f,d) for f,d in product((-120,0,120),(.85,1,1.15)))
    for part in ('train','validation'):
        for sid in split[part]['samples']:
            target=ds.load(sid)['target']; grid=MaskGrid(target.shape,2)
            problem=InverseProblem(target,grid,SETTINGS,corners=corners,dose=1.6,objective=Objective(slope=18,tv=.01,binary=.01,risk=15))
            p,trace=equal_budget(problem,'adam',40,42); masks[sid+'_target']=target; masks[sid+'_adam_42']=grid.binary(p); masks[sid+'_initial_42']=grid.binary(grid.initial(target)); mask_reports[sid]=trace
    with np.load(prior/'benchmark.npz',allow_pickle=False) as data: masks.update({k:data[k] for k in data.files})
    np.savez_compressed(out/'masks.npz',**{k:v for k,v in masks.items() if k.endswith(('_target','_adam_42','_initial_42'))})
    def envs(part,mask='adam'):
        return [(sid,ManufacturingEnv(ds.load(sid)['target'],masks[f'{sid}_{mask}_42'])) for sid in split[part]['samples']]
    tr=envs('train'); va=envs('validation'); te=envs('test'); val_scores=[]
    for a in range(5):
        for b in range(3):
            rr=evaluate(va,fixed(a,b),'validation',8); score=np.mean([r['mean_reward'] for r in rr]); val_scores.append(dict(dose=a,etch=b,score=float(score)))
    best=max(val_scores,key=lambda r:r['score']); print('validation fixed',best,flush=True)
    policies=[]; trainings=[]
    for method in ('tabular','dqn','ppo'):
        for seed in seeds:
            start=time.perf_counter(); agent,history=train(method,[e for _,e in tr],seed,episodes); policy=get_policy(agent)
            meta=dict(seed=seed,episodes=episodes,method=method,observation_schema=1)
            if method!='tabular':
                path=out/f'{method}-{seed}.pt'; checkpoint(agent,path,meta); restored,_=load_policy(path)
                for _,e in va:
                    ob=e.reset(seed_for('validation',0,0),MILD); assert policy(ob)==restored(ob); ob,_,_,_=e.step(policy(ob)); assert policy(ob)==restored(ob)
                policy=restored
            else: (out/f'tabular-{seed}.json').write_text(json.dumps([dict(state=list(k),q=v.tolist()) for k,v in sorted(agent.q.items())],indent=2)+'\n')
            vr=evaluate(va,policy,'validation',8); trainings.append(dict(**meta,history=history,validation=aggregate(vr),seconds=time.perf_counter()-start)); policies.append((method,seed,policy)); print(method,seed,history['trace'][-1],flush=True)
    results=[]
    for method,seed,policy in [('initial-fixed',None,fixed(4,1)),('adam-fixed',None,fixed(4,1)),('validation-fixed',None,fixed(best['dose'],best['etch'])),('feedback',None,feedback)]+policies:
        rr=evaluate(envs('test','initial') if method=='initial-fixed' else te,policy,'test',trials)
        results.append(dict(method=method,seed=seed,summary=aggregate(rr),results=rr)); print('test',method,seed,results[-1]['summary'],flush=True)
    return dict(version=__version__,external_validation=False,source=manifest['source'],split=split,episodes=episodes,seeds=list(seeds),trials_per_layout_regime=trials,torch=str(torch.__version__),numpy=np.__version__,python=sys.version.split()[0],reward='IoU - 0.03*min(component discrepancies,5) + 0.1*acceptance',curriculum='first quarter quiet, second mild, second half 50/50 mild/stress',training=trainings,fixed_validation_candidates=val_scores,selected_fixed=best,results=results,mask_archive_sha256=hashlib.sha256((out/'masks.npz').read_bytes()).hexdigest(),mask_generation=mask_reports,notes='All masks per-layout numerical optimization, including held-out test masks from MVP05; no RL training on test designs. No policy seed selection. Equal episodes, not equal gradient updates or wall clock. Two test design groups only. DQN/PPO native PyTorch. SAC deferred: existing actions discrete; continuous etching needs a different model. No industrial calibration.')
def main():
    p=argparse.ArgumentParser(); p.add_argument('--results',type=Path,default=Path('results')); p.add_argument('--episodes',type=int,default=800); p.add_argument('--trials',type=int,default=48); a=p.parse_args()
    if a.episodes<4 or a.trials<2: p.error('Need >=4 episodes and >=2 trials')
    report=run(a.results,a.episodes,a.trials); (a.results/'mvp07'/'learning.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
if __name__=='__main__': main()

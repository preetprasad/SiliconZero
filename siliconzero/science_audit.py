"""Recompute MVP09 results and paired ablations from archived trial records."""
import argparse, json
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from .science import collapse,generate_designs,verify_designs,digest,grouped_bootstrap,AblatedEnv
from .science_demo import summarize,train
from .robust import RiskPPO

def run(root,repeat_training=False):
    root=Path(root); out=root/'mvp09'; r=json.loads((out/'science.json').read_text()); groups=defaultdict(list)
    for x in r['results']: groups[x['method'],x['policy_seed'],x['regime']].append(x)
    audit=[]
    for (m,s,reg),rows in groups.items():
        a=np.array([x['actions'] for x in rows]); per=defaultdict(list)
        for x in rows: per[x['sample']].append(x)
        audit.append(dict(method=m,seed=s,regime=reg,**collapse(rows),unique_exposure=int(len(np.unique(a[:,0]))),unique_etch=int(len(np.unique(a[:,1]))),within_tile_fixed_fraction=float(np.mean([collapse(v)['fixed'] for v in per.values()]))))
    (out/'policy-audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    a,m=generate_designs(r['config']['groups']); assert m==r['manifest']
    with np.load(root/'mvp07/masks.npz',allow_pickle=False) as f: prior=[digest(f[k]) for k in f.files if k.endswith('_target')]
    verify_designs(a,m,prior)
    with np.load(out/'designs.npz',allow_pickle=False) as f:
        masks={sid:f[sid+'_mask'] for sid in a}
        for sid,t in a.items():
            np.testing.assert_array_equal(t,f[sid+'_target']); assert digest(masks[sid])==r['mask_generation'][sid]['mask_sha256']
    for method,v in r['summary'].items():
        for regime,s in v.items(): assert s==summarize([x for x in r['results'] if x['method']==method and x['regime']==regime])
    for q in r['policy_audits']:
        v=collapse([x for x in r['results'] if x['method']==q['method'] and x['policy_seed']==q['seed']]); assert all(q[k]==x for k,x in v.items())
    # Average seeds on the same layout/trial, resample entire design groups.
    dm={x['sample']:x['design'] for x in m}; gs=r['split']['test']; trials=r['config']['trials']; ablations={}
    for other in ('risk-low','no-metrology','coarse','legacy-reward','model'):
        ablations[other]={}
        for reg in r['config']['regimes']:
            def mat(method,key):
                by=defaultdict(list)
                for x in r['results']:
                    if x['method']==method and x['regime']==reg: by[x['sample'],x['trial']].append(float(x[key]))
                return np.array([[np.mean(by[s,i]) for s in sorted(k for k,v in dm.items() if v==g) for i in range(trials)] for g in gs])
            ablations[other][reg]={key:grouped_bootstrap(mat('risk-high',key)-mat(other,key)) for key in ('iou','passed','defects')}
    (out/'ablations.json').write_text(json.dumps(ablations,indent=2)+'\n')
    feasibility={}
    for reg in r['config']['regimes']:
        rows=[x for x in r['oracle'] if x['regime']==reg]; candidates=[y for x in rows for y in x['candidates']]
        feasibility[reg]=dict(scenarios=len(rows),recipe_evaluations=len(candidates),max_iou=max(x['iou'] for x in candidates),scenarios_reaching_iou_threshold=sum(x['max_iou']>=.9 for x in rows),scenarios_with_topology_free_recipe=sum(any(y['defects']==0 for y in x['candidates']) for x in rows),scenarios_with_passing_recipe=sum(x['recipes_passing']>0 for x in rows),mean_best_iou=float(np.mean([x['max_iou'] for x in rows])))
    (out/'feasibility.json').write_text(json.dumps(feasibility,indent=2)+'\n')
    verified=False
    if repeat_training:
        torch.set_num_threads(1); torch.use_deterministic_algorithms(True); seed=r['config']['seeds'][0]; n=r['config']['high']; envs=[(x['sample'],AblatedEnv(a[x['sample']],masks[x['sample']])) for x in m if x['partition']=='train']; new,trace,calls=train(envs,seed,n,True); old,_=RiskPPO.load(out/f'risk-high-{seed}.pt'); tr=next(x['trace'] for x in r['training'] if x['method']=='risk-high' and x['seed']==seed); assert trace==tr and calls==n
        assert all(torch.equal(v,old.net.state_dict()[k]) for k,v in new.net.state_dict().items()); assert np.array_equal(new.dual,old.dual); verified=True
    report=dict(dataset_regeneration='exact',mask_integrity='verified',aggregate_recomputation='exact',policy_audit_recomputation='exact',prior_duplicate_check='verified against MVP07 target archive',full_benchmark_rerun=False,high_budget_training_replay=verified,small_seeded_training_replay='tested in pytest')
    (out/'reproducibility.json').write_text(json.dumps(report,indent=2)+'\n'); print(report)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--results',type=Path,default=Path('results')); p.add_argument('--repeat-training',action='store_true'); x=p.parse_args(); run(x.results,x.repeat_training)

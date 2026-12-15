"""MVP 1.0 continuous controls feasibility experiment. No new RL training."""
from pathlib import Path
from dataclasses import asdict
import argparse,json,platform,time
import numpy as np
from .continuous import Trial, Setpoints, candidates, scan, select
from .stochastic import NoiseConfig
from .robust_demo import REGIMES
from .risk import lower_cvar


def write_json(path,data):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


def run(root=Path('results'),trials=3,power=4):
    if not 1<=trials<=100: raise ValueError('trials must be 1..100')
    root=Path(root); out=root/'mvp10'; out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((root/'mvp09/manifest.json').read_text()); test=[r for r in manifest if r['partition']=='test']; legacy,dose,joint=candidates(power)
    rows=[]; raw_candidates=[]; plans={}; gallery={}; samples={}; counts={'planning_exposures':0,'planning_recipes':0,'diagnostic_exposures':0,'diagnostic_recipes':0,'deployment_exposures':0,'deployment_recipes':0}; start=time.perf_counter()
    with np.load(root/'mvp09/designs.npz',allow_pickle=False) as f:
        for j,r in enumerate(test):
            sid=r['sample']; target=f[sid+'_target']; mask=f[sid+'_mask']; nom=Trial(target,mask)
            rr=scan(nom,joint); pl=select(rr,'utility'); plans[sid]=pl
            counts['planning_exposures']+=nom.exposures; counts['planning_recipes']+=nom.recipes
            samples[sid]=dict(target=target.astype(int).tolist(),mask=mask.astype(int).tolist(),design=r['design'])
            for reg,(noise,_) in REGIMES.items():
                for i in range(trials):
                    seed=int(np.random.SeedSequence([100906,j,i]).generate_state(1,dtype=np.uint64)[0]); t=Trial(target,mask,seed,noise)
                    allrows=scan(t,joint); l=len(legacy)*3; d=len(dose)*3
                    raw_candidates.append(dict(sample=sid,regime=reg,trial=i,seed=seed,candidates=allrows))
                    # Each hindsight diagnostic can choose separately for geometric and joint acceptance.
                    for name,subset in [('legacy-hindsight',allrows[:l]),('dose-hindsight',allrows[:d]),('joint-hindsight',allrows)]:
                        b=select(subset,'iou'); a=select(subset,'acceptance')
                        rows.append(dict(sample=sid,design=r['design'],regime=reg,trial=i,seed=seed,method=name,**b,any_pass=bool(a['passed']),acceptance_choice=a))
                    counts['diagnostic_exposures']+=t.exposures; counts['diagnostic_recipes']+=t.recipes
                    # Deployable fixed and layout-dependent nominal control; no disturbance access.
                    for name,c,e in [('adam-fixed',Setpoints(),1),('nominal-plan',Setpoints(**pl['control']),pl['etch'])]:
                        v=t.assess(c,(e,),arrays=(i==0))[0]; arr=v.pop('arrays',None)
                        rows.append(dict(sample=sid,design=r['design'],regime=reg,trial=i,seed=seed,method=name,**v,any_pass=v['passed']))
                        if arr is not None:
                            gallery[f'{sid}|{reg}|{name}']=dict(aerial=arr['aerial'].tolist(),opening=arr['opening'].astype(int).tolist(),printed=arr['printed'].astype(int).tolist(),metrics=v,seed=seed)
                        counts['deployment_exposures']+=1; counts['deployment_recipes']+=1
            print('completed',sid,flush=True)
    summary={}
    for name in dict.fromkeys(r['method'] for r in rows):
        summary[name]={}
        for reg in REGIMES:
            a=[r for r in rows if r['method']==name and r['regime']==reg]; x=[r['iou'] for r in a]
            summary[name][reg]=dict(n=len(a),mean_iou=float(np.mean(x)),max_iou=max(x),min_iou=min(x),pooled_cvar10=lower_cvar(x),mean_defects=float(np.mean([r['defects'] for r in a])),topology_free=float(np.mean([r['defects']==0 for r in a])),any_pass=sum(r['any_pass'] for r in a))
    report=dict(external_validation=False,scope='same MVP09 synthetic test designs, fresh disturbance seeds; exploratory retrospective diagnostics, not unseen designs',trials_per_tile=trials,controls=dict(legacy=len(legacy),dose=len(dose),joint=len(joint),sobol_power=power,sobol_seed=1001,bounds=dict(dose=[.65,1.6],focus_nm=[-120,120],x_nm=[-20,20],y_nm=[-20,20]),etch_indices=[0,1,2]),counts=counts,summary=summary,plans=plans,rows=rows,seconds=time.perf_counter()-start,python=platform.python_version(),numpy=np.__version__,noise={k:asdict(v[0]) for k,v in REGIMES.items()},caveat='Finite sampled controls, not a proof of continuous-space infeasibility. Hindsight methods are not deployable. Pooled CVaR differs from earlier within-layout CVaR. No physical calibration.')
    write_json(out/'continuous.json',report); write_json(out/'continuous-summary.json',{k:v for k,v in report.items() if k not in ('rows','plans')}); (out/'gallery.json').write_text(json.dumps(dict(samples=samples,frames=gallery),separators=(',',':'),allow_nan=False)+'\n'); (out/'candidates.json').write_text(json.dumps(raw_candidates,separators=(',',':'),allow_nan=False)+'\n'); return report

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--results',type=Path,default=Path('results')); p.add_argument('--trials',type=int,default=3); p.add_argument('--power',type=int,default=4); a=p.parse_args(); run(a.results,a.trials,a.power)

"""Reproducible inverse lithography benchmark, synthetic layouts only."""
import argparse, json, time, platform, hashlib, sys
from dataclasses import asdict
from pathlib import Path
from itertools import product
import numpy as np
import scipy
from . import __version__
from .contracts import Grid, Disturbance
from .geometry import LayerKey, LayerSpec, Window, rasterize
from .gds import read_gds
from .optics import ImagingConfig, Illumination, Pupil
from .inverse import MaskGrid, Objective, InverseProblem, optimise, bayesian_search, biased_mask, BinaryRules, polish_binary, mask_audit


def run(fixture, array_output, steps=100):
    layer=rasterize(read_gds(fixture).flatten('TOP'),Window(Grid()),{LayerKey(1):LayerSpec('active','silicon'),LayerKey(2,7):LayerSpec('contact','metal')},mode='area')['active']
    synthetic=np.zeros((64,64),bool); synthetic[8:26,8:17]=1; synthetic[8:17,17:26]=1; synthetic[8:26,32:42]=1; synthetic[33:50,9:20]=1; synthetic[33:44,30:53]=1; synthetic[44:55,43:53]=1
    settings=ImagingConfig(Illumination.poles(.7,4,45)); dose=1.6; grid=MaskGrid((64,64),2); obj=Objective(slope=18,tv=.01,binary=.01,risk=15)
    training=tuple(Disturbance(f,d) for f,d in product((-120,0,120),(.85,1.,1.15)))
    evaluation=tuple(Disturbance(f,d) for f,d in product((-160,-80,0,80,160),(.8,.9,1.,1.1,1.2)))
    nominal=(Disturbance(0,1),)
    report=dict(version=__version__,software=dict(python=sys.version.split()[0],numpy=np.__version__,scipy=scipy.__version__,platform=platform.platform()),fixture_sha256=hashlib.sha256(Path(fixture).read_bytes()).hexdigest(),settings=asdict(settings),dose=dose,objective=asdict(obj),tile=grid.tile,steps=steps,training_corners=[asdict(c) for c in training],evaluation_corners=[asdict(c) for c in evaluation],evaluation_note='24 of 25 evaluation corners not used in robust training; nominal shared. Fixed synthetic layouts optimized separately, not held-out-layout generalization. Binary mask, threshold resist, zero etch bias. Different search spaces and unequal cost; no algorithm superiority claim.',layouts=[])
    arrays={}
    for name,target in [('gds_hierarchy',layer.mask),('synthetic_elbows',synthetic)]:
        robust=InverseProblem(target,grid,settings,corners=training,dose=dose,objective=obj)
        nom=InverseProblem(target,grid,settings,corners=nominal,dose=dose,objective=obj)
        test=InverseProblem(target,grid,settings,corners=evaluation,dose=dose,objective=obj)
        initial=grid.initial(target); start=np.clip(initial,.05,.95); record={'name':name,'target_sha256':hashlib.sha256(target.tobytes()).hexdigest(),'methods':[]}; arrays[name+'_target']=target
        def add(label,p,trace=None,seconds=0.,problem=robust):
            b=grid.binary(p); ev=test.evaluate(p); n=next(r for r in ev['corners'] if r['focus_nm']==0 and r['dose_multiplier']==1)
            nonnom=[r for r in ev['corners'] if (r['focus_nm'],r['dose_multiplier'])!=(0,1)]
            row=dict(method=label,training_objective=robust.value_grad(p,gradient=False)[0],binary_training_objective=robust.value_grad(grid.initial(b),gradient=False)[0],nominal_iou=n['geometry']['iou'],nominal_topology=n['topology'],heldout_mean_iou=float(np.mean([r['geometry']['iou'] for r in nonnom])),heldout_worst_iou=min(r['geometry']['iou'] for r in nonnom),evaluation=ev,optimisation=trace,seconds=seconds,mask_sha256=hashlib.sha256(b.tobytes()).hexdigest()); record['methods'].append(row)
            arrays[name+'_'+label+'_mask']=b; arrays[name+'_'+label+'_soft']=p; arrays[name+'_'+label+'_nominal_intensity']=test.intensities(grid.initial(b))[0.]; print(name,label, 'nom',round(row['nominal_iou'],4),'worst',round(ev['worst_iou'],4),'mean',round(ev['mean_iou'],4),'pass',ev['passing_corners'],flush=True)
        add('tile_target',initial)
        for label,problem,method,lr in [('nominal_adam',nom,'adam',.06),('robust_gd',robust,'gd',2.),('robust_adam',robust,'adam',.06)]:
            t=time.perf_counter(); p,trace=optimise(problem,start,method,steps,lr); add(label,p,trace,time.perf_counter()-t)
        t=time.perf_counter(); candidate,trace=bayesian_search(lambda x:robust.value_grad(biased_mask(target,grid,x[0],x[1]),gradient=False)[0],[(-4,5),(.15,2.5)],budget=32,seed=42); trace['best_parameters']=candidate.tolist(); add('robust_gp_ei',biased_mask(target,grid,*candidate),trace,time.perf_counter()-t)
        # Hard perimeter budget: twice the original tile mask perimeter. Choose
        # feasible start by training objective only, then refine binary tiles.
        rules=BinaryRules(max_perimeter=2*mask_audit(grid.binary(initial),grid.tile)['perimeter_pixel_edges'])
        feasible=[r for r in record['methods'] if rules.passes(r['evaluation']['mask_audit'])]
        chosen=min(feasible,key=lambda r:r['binary_training_objective'])
        start_binary=grid.initial(arrays[name+'_'+chosen['method']+'_mask'])
        t=time.perf_counter(); p,trace=polish_binary(robust,start_binary,rules=rules,budget=160); trace['start_method']=chosen['method']; add('constrained_binary',p,trace,time.perf_counter()-t)
        # Quantitative central differences, varying step size for independent directions.
        rng=np.random.default_rng(43); p=rng.uniform(.2,.8,grid.parameter_shape); v,g=robust.value_grad(p); d=rng.normal(size=p.shape); d/=np.linalg.norm(d); exact=float((g*d).sum()); record['gradient_check']={'analytic':exact,'sweep':[]}
        for h in (1e-2,1e-3,1e-4,1e-5,1e-6):
            num=(robust.value_grad(p+h*d,gradient=False)[0]-robust.value_grad(p-h*d,gradient=False)[0])/(2*h); record['gradient_check']['sweep'].append(dict(step=h,numerical=num,absolute_error=abs(num-exact)))
        from .inverse import CorrectedMaskBackend
        from .core import ProcessEngine
        from .contracts import Scenario, ProcessConfig, ExposureAction, EtchAction
        engine=ProcessEngine(ProcessConfig(),CorrectedMaskBackend(grid.binary(arrays[name+'_constrained_binary_soft']),settings))
        engine.reset(Scenario(Grid(),0,target,Disturbance(0,1))); engine.step(ExposureAction(4)); result=engine.step(EtchAction(1))
        expected=record['methods'][-1]['nominal_iou']; assert abs(result.reward-expected)<1e-14
        record['process_engine_replay']={'method':'constrained_binary','iou':result.reward,'expected_iou':expected}
        report['layouts'].append(record)
    np.savez_compressed(array_output,**arrays); return report


def main():
    p=argparse.ArgumentParser(); p.add_argument('--fixture',type=Path,default=Path('results/mvp02/hierarchy.gds')); p.add_argument('--output',type=Path,default=Path('results/mvp04/inverse.json')); p.add_argument('--steps',type=int,default=100); a=p.parse_args(); a.output.parent.mkdir(parents=True,exist_ok=True); r=run(a.fixture,a.output.with_suffix('.npz'),a.steps); a.output.write_text(json.dumps(r,indent=2)+'\n')
if __name__=='__main__': main()

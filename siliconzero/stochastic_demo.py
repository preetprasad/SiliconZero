"""Paired Monte Carlo evaluation of archived synthetic MVP 0.5 masks."""
import argparse, json, hashlib, platform, sys
from dataclasses import asdict
from pathlib import Path
import numpy as np
import scipy
from . import __version__
from .contracts import Grid, ProcessConfig, ExposureAction, EtchAction
from .optics import Illumination, ImagingConfig
from .stochastic import NoiseConfig, make_engine, straight_edge_roughness, correlated_field, stream, shot_exposure
from .risk import summarize, paired_stratified_bootstrap
from .physics import metrics
from .verification import topology, Acceptance
from .datasets import Dataset, design_split
MILD=NoiseConfig(focus_sd_nm=40,dose_log_sd=.035,overlay_sd_nm=4,spatial_dose_log_sd=.025,threshold_log_sd=.025,photons_per_unit=400,metrology_ratio_sd=.025)
STRESS=NoiseConfig(focus_sd_nm=85,dose_log_sd=.08,overlay_sd_nm=10,spatial_dose_log_sd=.06,threshold_log_sd=.07,photons_per_unit=100,metrology_ratio_sd=.06)
SETTINGS=ImagingConfig(Illumination.poles(.7,4,45))

def run_trial(target,mask,noise,seed,feedback=False,settings=SETTINGS):
    e=make_engine(target,mask,ProcessConfig(),settings,noise,seed)
    b=e.step(ExposureAction(4)).observation.area_bin
    idx=(2 if b<=1 else 0 if b>=5 else 1) if feedback else 1
    e.step(EtchAction(idx)); s=e.state; g=metrics(target,s.final); t=topology(target,s.final)
    return dict(seed=int(seed),iou=g['iou'],mismatch_pixels=g['mismatch_pixels'],topology=t,passed=Acceptance().passes(g,t),observed_bin=b,etch_index=idx,true_area_ratio=float(s.opening.sum()/s.scenario.target.sum()),observed_area_ratio=e.measured_area_ratio(),disturbance=asdict(s.scenario.disturbance),overlay_xy_nm=e.backend.realization.overlay_xy_nm),s.final

def summary(rows): return summarize([r['iou'] for r in rows],np.array([r['passed'] for r in rows],bool))
def seed_for(master,layout,trial): return int(np.random.SeedSequence(master,spawn_key=(layout,trial)).generate_state(1,dtype=np.uint64)[0])

def run(root,trials=128,master=60601):
    root=Path(root); prior=root/'mvp05'; m=json.loads((prior/'manifest.json').read_text()); ds=Dataset(prior/'synthetic-fixtures',m); ds.verify(); ids=design_split(m)['test']['samples']; mf=prior/'benchmark.npz'; prev=json.loads((prior/'benchmark.json').read_text()); rows=[]; arrays={}; sums={}; comparisons={}; regression=[]
    methods={'initial-fixed':('initial',False),'adam-fixed':('adam',False),'adam-feedback':('adam',True)}
    with np.load(mf,allow_pickle=False) as data:
        for sid in ids:
            target=ds.load(sid)['target']
            if not np.array_equal(data[sid+'_target'],target): raise ValueError('Target mismatch')
            for method in ('initial','adam'):
                mask=data[f'{sid}_{method}_42']; old=next(r for r in prev['runs'] if r['sample']==sid and r['method']==method)
                if hashlib.sha256(mask.tobytes()).hexdigest()!=old['mask_sha256']: raise ValueError('Mask hash mismatch')
                row,_=run_trial(target,mask,NoiseConfig(),0)
                if row['iou']!=old['metrics']['iou']: raise ValueError('No-noise regression mismatch')
                regression.append(dict(sample=sid,method=method,iou=row['iou'],exact=True))
        for regime,noise in [('mild',MILD),('stress',STRESS)]:
            sums[regime]={}; comparisons[regime]={}; grouped={k:[] for k in methods}
            for j,sid in enumerate(ids):
                target=data[sid+'_target']
                for method,(maskname,feedback) in methods.items():
                    mask=data[f'{sid}_{maskname}_42']; rr=[]
                    for i in range(trials):
                        row,final=run_trial(target,mask,noise,seed_for(master,j,i),feedback); rr.append(row)
                        if i==0: arrays[f'{regime}_{sid}_{method}_sample0']=final
                    rows.append(dict(regime=regime,sample=sid,design=ds.samples[sid]['design_id'],method=method,summary=summary(rr),trials=rr)); grouped[method].append(rr)
                print(regime,sid,'done',flush=True)
            for method,g in grouped.items():
                s=[summary(rr) for rr in g]
                sums[regime][method]=dict(trials=len(g)*trials,accepted=sum(v['accepted'] for v in s),**{k:float(np.mean([v[k] for v in s])) for k in ('acceptance','mean_iou','lower_cvar_iou','p05_iou')},worst_iou=min(v['worst_iou'] for v in s))
            for first,second in [('adam-fixed','initial-fixed'),('adam-feedback','adam-fixed')]:
                for metric in ('iou','passed'):
                    delta=np.array([[float(a[metric])-float(b[metric]) for a,b in zip(ra,rb)] for ra,rb in zip(grouped[first],grouped[second])]); comparisons[regime][f'{first}_minus_{second}_{metric}']=paired_stratified_bootstrap(delta,master)
        sid=ids[0]; target=data[sid+'_target']; mask=data[f'{sid}_adam_42']; ablations={}
        configs={'quiet':NoiseConfig(),'focus':NoiseConfig(focus_sd_nm=85),'global_dose':NoiseConfig(dose_log_sd=.08),'overlay':NoiseConfig(overlay_sd_nm=10),'spatial_dose':NoiseConfig(spatial_dose_log_sd=.06),'threshold':NoiseConfig(threshold_log_sd=.07),'shot':NoiseConfig(photons_per_unit=100),'all':STRESS}
        for name,noise in configs.items():
            rr=[run_trial(target,mask,noise,seed_for(master,0,i))[0] for i in range(trials)]; ablations[name]=dict(noise=asdict(noise),summary=summary(rr),trials=rr)
        line=np.zeros((64,64),bool); line[:,26:38]=True; roughness={}
        for name,noise in {'quiet':NoiseConfig(),'threshold':NoiseConfig(threshold_log_sd=.15),'shot':NoiseConfig(photons_per_unit=40),'both':NoiseConfig(threshold_log_sd=.15,photons_per_unit=40)}.items():
            vals=[]
            for i in range(trials):
                _,final=run_trial(line,line,noise,seed_for(master,99,i),settings=ImagingConfig()); vals.append(straight_edge_roughness(final[8:-8,18:46],20))
                if i==0: arrays['line_'+name]=final
            valid=[v['three_sigma_nm'] for v in vals if v['three_sigma_nm'] is not None]; roughness[name]=dict(noise=asdict(noise),mean_three_sigma_nm=float(np.mean(valid)) if valid else None,valid_trials=len(valid),mean_excluded_rows=float(np.mean([v['excluded_rows'] for v in vals])),trials=vals)
    shot=shot_exposure(np.full((400,400),.5),100,stream(master,'photons')); fs=np.array([correlated_field(Grid(32,32,20),80,stream(seed_for(master,88,i),'dose_field')) for i in range(128)])
    stats=dict(shot_mean=float(shot.mean()),shot_variance=float(shot.var()),expected_shot_mean=.5,expected_shot_variance=.005,field_mean=float(fs.mean()),field_variance=float(fs.var()),field_adjacent_correlation=float(np.corrcoef(fs.ravel(),np.roll(fs,1,axis=2).ravel())[0,1]),field_lag8_correlation=float(np.corrcoef(fs.ravel(),np.roll(fs,8,axis=2).ravel())[0,1]))
    return dict(version=__version__,external_validation=False,source=m['source'],master_seed=master,trials_per_layout=trials,layouts=ids,masks_sha256=hashlib.sha256(mf.read_bytes()).hexdigest(),software=dict(python=sys.version.split()[0],numpy=np.__version__,scipy=scipy.__version__,platform=platform.platform()),optics=asdict(ProcessConfig().optics),imaging=asdict(SETTINGS),noise_regimes={'mild':asdict(MILD),'stress':asdict(STRESS)},acceptance=asdict(Acceptance()),deterministic_regression=regression,summary=sums,paired_comparisons=comparisons,results=rows,ablation_layout=ids[0],ablations=ablations,straight_edge=roughness,distribution_checks=stats,notes='Synthetic fixed layouts, not physical yield. Per-layout Wilson intervals conditional on IID seeds. Aggregate CVaR is mean per-layout worst 10% IoU. Bootstrap resamples within fixed layouts, not new designs; rare-event intervals may be degenerate. Shared seeds for Poisson but draws depend on rates. One-factor ablation is not additive. Photon scale and threshold noise illustrative; overlay is image registration, not multilayer overlay. LER excludes invalid rows, 20 nm raster. No new training.'),arrays

def main():
    p=argparse.ArgumentParser(); p.add_argument('--results',type=Path,default=Path('results')); p.add_argument('--trials',type=int,default=128); p.add_argument('--seed',type=int,default=60601); a=p.parse_args()
    if not 2<=a.trials<=10000: p.error('trials must be in [2,10000]')
    out=a.results/'mvp06'; out.mkdir(parents=True,exist_ok=True); report,arrays=run(a.results,a.trials,a.seed); (out/'stochastic.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n'); np.savez_compressed(out/'stochastic.npz',**arrays)
if __name__=='__main__': main()

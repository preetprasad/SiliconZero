"""Deterministic numerical experiments for the MVP 0.3 optical backend."""
import argparse, json, time, platform, sys, hashlib
from pathlib import Path
import numpy as np
import scipy
from . import __version__
from .optics import Illumination, Pupil, ImagingConfig, abbe, compile_socs, hopkins_direct, PartialCoherenceBackend
from .physics import Optics, metrics
from .contracts import Grid, ProcessConfig, Disturbance, ExposureAction, EtchAction
from .core import ProcessEngine
from .geometry import LayerKey, LayerSpec, Window, rasterize, layout_scenario
from .gds import read_gds
from .verification import topology, process_window
from .provenance import manifest

def error(a,b):
    return dict(max_abs=float(np.max(np.abs(a-b))),rmse=float(np.sqrt(np.mean((a-b)**2))),relative_l2=float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-30)))

def timed(fn,reps=3):
    times=[]
    for _ in range(reps):
        t=time.perf_counter(); v=fn(); times.append(time.perf_counter()-t)
    return v,float(np.median(times))

def run(fixture):
    grid=Grid(); w=Window(grid); config=ProcessConfig(grid,Optics())
    layer=rasterize(read_gds(fixture).flatten('TOP'),w,{LayerKey(1):LayerSpec('active','silicon'),LayerKey(2,7):LayerSpec('contact','metal')},mode='area')['active']
    m=layer.mask; source=Illumination.annular(.2,.8,3,12)
    pupil=Pupil(astigmatism=.04,coma=.03,spherical=.02)
    settings=ImagingConfig(source,pupil); focus=80.
    a,abbe_time=timed(lambda:abbe(m,focus,settings=settings))
    full,compile_time=timed(lambda:compile_socs(m.shape,focus,settings=settings))
    im,full_time=timed(lambda:full.image(m))
    report={'version':__version__,'software':{'python':sys.version.split()[0],'numpy':np.__version__,'scipy':scipy.__version__,'platform':platform.platform()},'fixture_sha256':hashlib.sha256(Path(fixture).read_bytes()).hexdigest(),'caution':'Uncalibrated scalar thin-mask model; no industrial or electrical validation. Timings are local medians of three runs.', 'equivalence':{'source_points':len(source.points),'focus_nm':focus,'abbe_seconds':abbe_time,'full_socs_compile_seconds':compile_time,'full_socs_image_seconds':full_time,**error(im,a)},'rank_sweep':[],'source_convergence':[],'padding_convergence':[],'spatial_convergence':[],'layout_recipes':[]}
    # Independent explicit quadratic-form reference on small asymmetric complex mask.
    rng=np.random.default_rng(25); tiny=rng.random((9,11))*np.exp(1j*rng.random((9,11)))
    ref=hopkins_direct(tiny,focus,settings=settings); report['explicit_tcc']={'shape':list(tiny.shape),'abbe':error(abbe(tiny,focus,settings=settings),ref),'socs':error(compile_socs(tiny.shape,focus,settings=settings).image(tiny),ref)}
    for rank in (1,2,4,8,12,24,36):
        c=compile_socs(m.shape,focus,settings=settings,rank=rank); pred,t=timed(lambda:c.image(m))
        report['rank_sweep'].append(dict(rank=rank,trace_retained=c.retained_fraction,image_seconds=t,**error(pred,a)))
    # Same physical mask/pupil; refine source quadrature only. Reference is finite, not exact continuum.
    ref=abbe(m,focus,settings=ImagingConfig(Illumination.annular(.2,.8,12,48),pupil))
    for r,t in ((1,8),(2,12),(3,12),(4,24),(6,32),(8,48),(12,48)):
        s=ImagingConfig(Illumination.annular(.2,.8,r,t),pupil); pred=abbe(m,focus,settings=s)
        report['source_convergence'].append(dict(radial=r,angular=t,points=r*t,**error(pred,ref)))
    # Edge feature: same mask/pixel/source; increase zero guard region, compare to 128px guard.
    edge=np.zeros((64,64)); edge[16:48,:8]=1; edge[30:45,30:38]=1
    psource=Illumination.poles(.7,4)
    ref=abbe(edge,focus,settings=ImagingConfig(psource,pupil,'zero',128))
    for pad in (0,8,16,32,64,96,128):
        pred=abbe(edge,focus,settings=ImagingConfig(psource,pupil,'zero' if pad else 'periodic',pad))
        report['padding_convergence'].append(dict(pad_pixels=pad,**error(pred,ref)))
    # Bandlimited analytic grating: consistent coordinates, sample against exact result.
    for pixel in (40,20,10,5):
        x=np.arange(800//pixel)*pixel; grating=np.tile(.5+.25*np.cos(2*np.pi*x/400),(800//pixel,1))
        pred=abbe(grating,optics=Optics(pixel_nm=pixel)); report['spatial_convergence'].append(dict(pixel_nm=pixel,**error(pred,grating**2)))
    # Nominal and process window for synthetic GDS, no claims of calibrated manufacturing improvement.
    scenario=layout_scenario(layer,w,Disturbance(0.,1.),family=0,seed=42)
    choices={'legacy':None,'coherent':PartialCoherenceBackend(),'disk':PartialCoherenceBackend(ImagingConfig(Illumination.annular(0,.7,3,12))),'annular':PartialCoherenceBackend(ImagingConfig(source)),'dipole_x':PartialCoherenceBackend(ImagingConfig(Illumination.poles(.7,2))),'quadrupole':PartialCoherenceBackend(ImagingConfig(Illumination.poles(.7,4,45)))}
    for name,backend in choices.items():
        e=ProcessEngine(config,backend); recipes=[]
        for d in range(5):
            for et in range(3):
                e.reset(scenario); e.step(ExposureAction(d)); e.step(EtchAction(et)); recipes.append(dict(dose_index=d,etch_index=et,**metrics(m,e.state.final),topology=topology(m,e.state.final)))
        best=max(recipes,key=lambda q:q['iou']); d,et=ExposureAction(best['dose_index']),EtchAction(best['etch_index'])
        e.reset(scenario); e.step(d); e.step(et)
        report['layout_recipes'].append(dict(illumination=name,best=best,recipes=recipes,provenance=manifest(e),process_window=process_window(e,scenario,d,et,[-160,-80,0,80,160],[.8,.9,1.,1.1,1.2])))
    return report

def main():
    p=argparse.ArgumentParser(); p.add_argument('--fixture',type=Path,default=Path('results/mvp02/hierarchy.gds')); p.add_argument('--output',type=Path,default=Path('results/mvp03/optics.json')); a=p.parse_args()
    result=run(a.fixture); a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(json.dumps(result,indent=2)+'\n')
    print('Full rank agreement:',result['equivalence']['max_abs']); print('Explicit TCC:',result['explicit_tcc']); print('Wrote',a.output)
if __name__=='__main__': main()

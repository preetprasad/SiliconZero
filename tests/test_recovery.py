import numpy as np
import pytest
from scipy.stats import poisson
from siliconzero.stochastic_inverse import (print_probability,translation,StochasticInverse,ensemble,fit_mask,convergence)
from siliconzero.stochastic import NoiseConfig,overlay_image
from siliconzero.stochastic_demo import MILD,STRESS
from siliconzero.contracts import Grid,ProcessConfig
from siliconzero.physics import Optics
from siliconzero.inverse import MaskGrid,Objective
from siliconzero.optics import ImagingConfig,Illumination
from siliconzero.continuous import Setpoints
from siliconzero.recovery_demo import audit_recovery
import json

@pytest.mark.parametrize('photons',[20,100,400])
def test_poisson_probability(photons):
    e=np.array([0.,.1,.35,.7]); t=np.full(4,.35); p,g=print_probability(e,t,photons)
    np.testing.assert_allclose(p,poisson.sf(np.ceil(t*photons)-1,e*photons),atol=1e-14)
    assert np.isfinite(g).all()

@pytest.mark.parametrize('p',[None,100,400])
def test_probability_gradient(p):
    e=np.array([.22,.35,.45]); t=np.full(3,.35); v,g=print_probability(e,t,p); h=1e-6
    np.testing.assert_allclose(g,(print_probability(e+h,t,p)[0]-print_probability(e-h,t,p)[0])/(2*h),rtol=2e-6,atol=1e-9)

@pytest.mark.parametrize('mode',['zero','periodic'])
@pytest.mark.parametrize('xy',[(0,0),(7,-13),(-25,23)])
def test_translation(mode,xy):
    a=np.random.default_rng(1).random((8,12)); b=np.random.default_rng(2).random(a.shape); S=translation(a.shape,xy,20,mode)
    np.testing.assert_allclose((S@a.ravel()).reshape(a.shape),overlay_image(a,xy,20,mode),atol=2e-15)
    assert np.vdot(S@a.ravel(),b.ravel())==pytest.approx(np.vdot(a.ravel(),S.T@b.ravel()))

@pytest.mark.parametrize('noise',[NoiseConfig(),MILD,STRESS])
@pytest.mark.parametrize('pad',[0,3])
def test_full_gradient(noise,pad):
    cfg=ProcessConfig(Grid(16,16,20),Optics()); t=np.zeros((16,16),bool); t[3:13,5:11]=1; grid=MaskGrid(t.shape,2)
    settings=ImagingConfig(Illumination.poles(.7,4,45),boundary='zero' if pad else 'periodic',pad_pixels=pad)
    problem=StochasticInverse(t,grid,ensemble(cfg,14,2,noise),Setpoints(1.23,30,7,-9),cfg,settings,Objective(risk=8))
    rng=np.random.default_rng(3); p=rng.uniform(.15,.85,grid.parameter_shape); d=rng.normal(size=p.shape); d/=np.linalg.norm(d); _,g=problem.value_grad(p); h=1e-5
    fd=(problem.value_grad(p+h*d,gradient=False)[0]-problem.value_grad(p-h*d,gradient=False)[0])/(2*h)
    assert np.sum(g*d)==pytest.approx(fd,abs=1e-8)


def test_fit_binary_and_replay():
    cfg=ProcessConfig(Grid(16,16,20),Optics()); t=np.zeros((16,16),bool); t[4:12,4:12]=1; rr=ensemble(cfg,16,2,MILD)
    a,c,r=fit_mask(t,t,rr,config=cfg,steps=2,polish_budget=3); b,d,s=fit_mask(t,t,rr,config=cfg,steps=2,polish_budget=3)
    np.testing.assert_array_equal(a,b); assert c==d and r==s; assert r['final_loss']<=r['start_loss']+1e-12; assert r['mask_audit']['tile_aligned']; assert r['mask_audit']['perimeter_pixel_edges']<=r['perimeter_limit']; assert r['gradient_calls']<=r['objective_calls']


def test_convergence():
    r=convergence(); assert [x['pitch_nm'] for x in r]==[20,10,5]; assert all(abs(x['coverage_area_nm2']-x['vector_area_nm2'])<1e-6 for x in r); assert r[0]['relative_intensity_l2']>r[1]['relative_intensity_l2']>0


def test_archive_audit():
    r=json.load(open('results/mvp11/recovery.json')); c=json.load(open('results/mvp11/candidates.json')); assert audit_recovery(r,c)['verified']; c[0]['candidates'][0]['passed']=not c[0]['candidates'][0]['passed']; assert not audit_recovery(r,c)['verified']

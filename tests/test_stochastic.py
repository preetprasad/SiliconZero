from dataclasses import replace
import numpy as np
import pytest
from scipy.stats import norm
from siliconzero.stochastic import (NoiseConfig, Realization, realize, stream, correlated_field, log_multiplier, overlay_image, shot_exposure, StochasticBackend, make_engine, straight_edge_roughness)
from siliconzero.risk import wilson, lower_cvar, summarize, paired_stratified_bootstrap
from siliconzero.contracts import Grid, ProcessConfig, Scenario, Disturbance, ExposureAction, EtchAction, Stage, AREA_BINS
from siliconzero.optics import ImagingConfig, Illumination, abbe
from siliconzero.physics import develop, etch_proxy
from siliconzero.stochastic_demo import run_trial, STRESS, seed_for

@pytest.fixture
def pattern():
    a=np.zeros((64,64),bool); a[10:40,15:27]=1; a[15:45,35:50]=1; return a

@pytest.mark.parametrize('kw',[{'focus_sd_nm':-1},{'dose_log_sd':1.01},{'threshold_log_sd':np.nan},{'overlay_sd_nm':-1},{'photons_per_unit':0},{'photons_per_unit':1e9},{'metrology_ratio_sd':True},{'overlay_boundary':'bad'},{'dose_corr_nm':-3}])
def test_invalid_noise(kw):
    with pytest.raises(ValueError): NoiseConfig(**kw)

def test_no_noise_realization():
    r=realize(Grid(),NoiseConfig(),42)
    assert r.disturbance==Disturbance(0,1) and r.overlay_xy_nm==(0,0) and r.metrology_error==0
    assert np.all(r.dose_field==1) and np.all(r.threshold_field==1)

def test_named_stream_stability():
    for name in ('global','photons','overlay','dose_field','threshold_field','metrology'):
        assert np.array_equal(stream(77,name).normal(size=10),stream(77,name).normal(size=10))
    assert not np.array_equal(stream(77,'global').normal(size=10),stream(77,'overlay').normal(size=10))
    assert len({seed_for(77,j,i) for j in range(3) for i in range(40)})==120

def test_ablation_independence():
    r=realize(Grid(),STRESS,42); q=realize(Grid(),replace(STRESS,threshold_log_sd=0,photons_per_unit=None),42)
    assert r.disturbance==q.disturbance and r.overlay_xy_nm==q.overlay_xy_nm and r.metrology_error==q.metrology_error
    assert np.array_equal(r.dose_field,q.dose_field) and not np.array_equal(r.threshold_field,q.threshold_field)

def test_realization_replay_and_immutability():
    r=realize(Grid(),STRESS,42); q=realize(Grid(),STRESS,42); p=realize(Grid(),STRESS,43)
    assert r.provenance()==q.provenance() and r.provenance()!=p.provenance()
    with pytest.raises(ValueError): r.dose_field.flags.writeable=True
    with pytest.raises(ValueError): replace(r,threshold_field=np.zeros(Grid().shape))
    with pytest.raises(ValueError): replace(r,dose_field=np.ones((2,2)))

@pytest.mark.parametrize('corr',[0,40,80])
def test_correlated_field_ensemble(corr):
    g=Grid(24,24,20); a=np.array([correlated_field(g,corr,stream(i,'dose_field')) for i in range(256)])
    assert abs(a.mean())<.15 and .82<a.var()<1.18
    c=np.corrcoef(a.ravel(),np.roll(a,1,axis=2).ravel())[0,1]
    assert abs(c)<.04 if corr==0 else c>.9

def test_zero_correlation_is_white():
    assert np.array_equal(correlated_field(Grid(),0,stream(3,'dose_field')),stream(3,'dose_field').standard_normal(Grid().shape))

def test_lognormal_mean():
    z=np.random.default_rng(8).normal(size=100000); a=log_multiplier(z,.4)
    assert np.all(a>0) and abs(a.mean()-1)<.01

@pytest.mark.parametrize('boundary',['zero','periodic'])
def test_overlay_translation(boundary):
    a=np.zeros((5,5)); a[1,1]=1
    b=overlay_image(a,(20,40),20,boundary); assert b[3,2]==1 and b.sum()==1
    c=overlay_image(a,(10,0),20,boundary); assert c[1,1]==c[1,2]==.5

def test_overlay_boundary():
    a=np.zeros((4,4)); a[1,-1]=1
    assert overlay_image(a,(20,0),20,'zero').sum()==0
    assert overlay_image(a,(20,0),20,'periodic')[1,0]==1

@pytest.mark.parametrize('scale',[20,100,1000])
def test_poisson_moments(scale):
    a=shot_exposure(np.full((400,400),.5),scale,stream(42,'photons'))
    assert abs(a.mean()-.5)<.004 and abs(a.var()/(.5/scale)-1)<.025
    assert np.array_equal(a,shot_exposure(np.full((400,400),.5),scale,stream(42,'photons')))

def test_poisson_disabled_and_zero():
    a=np.arange(9).reshape(3,3)/9
    assert np.array_equal(a,shot_exposure(a,None,stream(1,'photons')))
    assert not shot_exposure(np.zeros((4,4)),20,stream(1,'photons')).any()

@pytest.mark.parametrize('bias',[0,1,2])
def test_zero_noise_exact_forward(pattern,bias):
    settings=ImagingConfig(Illumination.poles(.7,4,45)); c=ProcessConfig(); e=make_engine(pattern,pattern,c,settings,NoiseConfig(),42)
    expected=abbe(pattern,0,c.optics,settings); assert np.array_equal(e.state.intensity,expected)
    e.step(ExposureAction(4)); assert np.array_equal(e.state.opening,develop(expected,1.6,c.optics))
    e.step(EtchAction(bias)); assert np.array_equal(e.state.final,etch_proxy(develop(expected,1.6,c.optics),EtchAction(bias).bias_px))

def test_measurement_does_not_change_physical_result(pattern):
    a=run_trial(pattern,pattern,STRESS,42); b=run_trial(pattern,pattern,replace(STRESS,metrology_ratio_sd=0),42)
    assert np.array_equal(a[1],b[1]) and a[0]['true_area_ratio']==b[0]['true_area_ratio']
    assert a[0]['observed_area_ratio']!=b[0]['observed_area_ratio']

def test_observation_consistency(pattern):
    e=make_engine(pattern,pattern,ProcessConfig(),ImagingConfig(),STRESS,42)
    assert e.observe().stage==Stage.EXPOSURE
    with pytest.raises(RuntimeError): e.measured_area_ratio()
    t=e.step(ExposureAction(4)); assert t.observation==e.observe()
    assert t.observation.area_bin==np.digitize(e.measured_area_ratio(),AREA_BINS)
    assert t.observation.encode().shape==(4,)
    assert e.step(EtchAction(1)).terminated
    assert e.observe().area_bin==t.observation.area_bin

def test_reset_bound_to_realization(pattern):
    e=make_engine(pattern,pattern,ProcessConfig(),ImagingConfig(),STRESS,42)
    s=e.state.scenario
    with pytest.raises(ValueError): e.reset(Scenario(s.grid,s.family,s.target,s.disturbance,43))
    with pytest.raises(ValueError): e.reset(Scenario(s.grid,s.family,s.target,Disturbance(0,1),42))

def test_replay_trial(pattern):
    a,pa=run_trial(pattern,pattern,STRESS,42,True); b,pb=run_trial(pattern,pattern,STRESS,42,True)
    assert a==b and np.array_equal(pa,pb)
    c,pc=run_trial(pattern,pattern,STRESS,43,True); assert c!=a and not np.array_equal(pa,pc)

def test_mask_immutable(pattern):
    e=make_engine(pattern,pattern,ProcessConfig(),ImagingConfig(),STRESS,42)
    pattern[:]=False; assert e.backend.mask.any() and e.state.scenario.target.any()
    with pytest.raises(ValueError): e.backend.mask.flags.writeable=True

def test_straight_edge_metric():
    a=np.zeros((12,12),bool); a[:,4:8]=1
    assert straight_edge_roughness(a,20)['rms_nm']==pytest.approx(0,abs=1e-12)
    a[::2,3]=1; r=straight_edge_roughness(a,20,detrend=False)
    assert r['rms_nm']==pytest.approx(10) and r['three_sigma_nm']==pytest.approx(30)
    a[0,:]=0; a[1,1]=1; assert straight_edge_roughness(a,20)['excluded_rows']==2
    assert straight_edge_roughness(np.zeros((4,4)),20)['rms_nm'] is None

@pytest.mark.parametrize('k,n,expected',[(0,128,(0,.0291369563)),(128,128,(.9708630437,1)),(9,128,(.0374297683,.1282348035)),(50,100,(.40383153,.59616847))])
def test_wilson(k,n,expected): assert wilson(k,n)==pytest.approx(expected,abs=1e-8)

@pytest.mark.parametrize('alpha,expected',[(.25,1),(.375,4/3),(.5,1.5),(1,2.5),(.1,1)])
def test_cvar_fractional(alpha,expected): assert lower_cvar([4,2,1,3],alpha)==pytest.approx(expected)

def test_summarize():
    s=summarize([.8,.9,1],np.array([False,True,True]),alpha=.5)
    assert s['accepted']==2 and s['mean_iou']==pytest.approx(.9) and s['lower_cvar_iou']==pytest.approx(2.5/3)

@pytest.mark.parametrize('fn',[lambda:wilson(-1,4),lambda:wilson(0,0),lambda:wilson(1,2,1),lambda:lower_cvar([1,np.nan]),lambda:lower_cvar([1],0),lambda:summarize([1],[1]),lambda:paired_stratified_bootstrap([[1,2]])])
def test_invalid_statistics(fn):
    with pytest.raises(ValueError): fn()

def test_stratified_bootstrap():
    d=np.array([[.1,.1,.1],[.3,.3,.3]]); s=paired_stratified_bootstrap(d,42,100)
    assert s['mean']==pytest.approx(.2) and s['interval']==pytest.approx([.2,.2])
    assert s==paired_stratified_bootstrap(d,42,100)

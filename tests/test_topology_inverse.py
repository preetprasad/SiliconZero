import numpy as np
import pytest
from siliconzero.topology_inverse import (scaled_noise,config_at,settings_at,upsample,connectivity_loss,TopologyInverse,cd_probes,cd_report,PhysicalTrial,fit,score)
from siliconzero.stochastic_demo import MILD,STRESS
from siliconzero.stochastic import NoiseConfig
from siliconzero.stochastic_inverse import ensemble,StochasticInverse
from siliconzero.continuous import Trial,Setpoints
from siliconzero.inverse import MaskGrid,mask_audit
from siliconzero.topology_demo import photon_study,audit

@pytest.mark.parametrize('pitch,expected',[(20,400),(10,100),(5,25)])
def test_count_density(pitch,expected):
    assert scaled_noise(MILD,pitch).photons_per_unit==expected
    assert scaled_noise(NoiseConfig(),pitch).photons_per_unit is None
    assert config_at(pitch).grid.rows*pitch==1280

@pytest.mark.parametrize('pitch',[0,-1,float('nan')])
def test_bad_pitch(pitch):
    with pytest.raises(ValueError): scaled_noise(MILD,pitch)

@pytest.mark.parametrize('weight',[0.,1.,2.])
def test_probability_gradient(weight):
    rng=np.random.default_rng(12); t=rng.random((8,8))>.5; p=rng.uniform(.2,.8,t.shape); d=rng.normal(size=p.shape); h=1e-6
    v,g=connectivity_loss(p,t,10,weight); numeric=(connectivity_loss(p+h*d,t,10,weight)[0]-connectivity_loss(p-h*d,t,10,weight)[0])/(2*h)
    assert np.sum(g*d)==pytest.approx(numeric,abs=1e-8)
    assert connectivity_loss(t.astype(float),t,10,weight)[0]==0

@pytest.mark.parametrize('weight',[0.,1.])
def test_optical_gradient(weight):
    cfg=config_at(20); g=MaskGrid(cfg.grid.shape,4); t=np.zeros(g.shape,bool); t[10:34,12:24]=1; rng=np.random.default_rng(3); p=rng.uniform(.2,.8,g.parameter_shape); d=rng.normal(size=p.shape); rs=ensemble(cfg,42,2); obj=TopologyInverse(t,g,rs,config=cfg,weight=weight); h=1e-5
    v,grad=obj.value_grad(p); numerical=(obj.value_grad(p+h*d,gradient=False)[0]-obj.value_grad(p-h*d,gradient=False)[0])/(2*h)
    assert np.sum(grad*d)==pytest.approx(numerical,abs=1e-7)
    if weight==0:
        old=StochasticInverse(t,g,rs,config=cfg); a,b=old.value_grad(p); assert a==pytest.approx(v,abs=1e-12); np.testing.assert_allclose(b,grad,atol=1e-12)

def test_cd_identity_and_absence():
    t=np.zeros((64,64),bool); t[8:40,12:24]=1; probes=cd_probes(t,20); same=cd_report(t,probes,20); assert same['cd_pass'] and same['cd_mean_nm']==0
    blank=cd_report(np.zeros_like(t),probes,20); assert not blank['cd_pass'] and blank['cd_missing']==len(probes)
    shifted=np.roll(t,1,1); assert cd_report(shifted,probes,20)['cd_mean_nm']>=0

@pytest.mark.parametrize('noise',[NoiseConfig(),MILD,STRESS])
def test_inherited_20nm(noise):
    t=np.zeros((64,64),bool); t[8:32,10:30]=1; c=Setpoints(1.3,45,3,-4)
    a=Trial(t,t,123,noise).assess(c,arrays=True); b=PhysicalTrial(t,t,123,noise,20).assess(c,arrays=True)
    for x,y in zip(a,b):
        for k in ('iou','defects','passed'): assert x[k]==y[k]
        np.testing.assert_array_equal(x['arrays']['printed'],y['arrays']['printed'])

def test_photon_area_study():
    for r in photon_study():
        assert abs(r['mean']-.5)<.002
        assert abs(r['variance']-.00125)<.00007

@pytest.mark.parametrize('method',['coarse-pixel','multires-pixel','multires-topology'])
def test_fit_constraints(method):
    t=np.zeros((64,64),bool); t[8:24,12:24]=1; t[32:48,24:44]=1
    m,e,tr=fit(t,t,1240,method,steps=1,polish=1); assert m.shape==(128,128); assert mask_audit(m,4)['tile_aligned']; assert tr['perimeter_nm']<=tr['perimeter_limit_nm']; assert tuple(tr['final_score'])>=tuple(tr['initial_score']); assert tr['final_score'][4]>=tr['initial_score'][4]; assert tr['selection_recipes']==24

def test_lexicographic_score():
    r=dict(strict=False,passed=False,defects=0,cd_within=.8,iou=.8); assert score([dict(r,strict=True,passed=True)])>score([r])

def test_replay_mask_fit():
    t=np.zeros((64,64),bool); t[12:28,16:40]=1
    a,e,x=fit(t,t,12345,'multires-topology',steps=2,polish=2)
    b,f,y=fit(t,t,12345,'multires-topology',steps=2,polish=2)
    np.testing.assert_array_equal(a,b); assert e==f and x==y

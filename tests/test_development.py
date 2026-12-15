import numpy as np
import pytest
from dataclasses import replace
from siliconzero.development import Development,DevelopmentTrial,DevelopmentInverse,sensitivities,calibrate_uncertainty,SENSITIVITIES
from siliconzero.chemical_adjoint import ChemicalSolver,Ramp
from siliconzero.reaction import Kinetics
from siliconzero.inverse import MaskGrid
from siliconzero.topology_inverse import config_at,settings_at,scaled_noise
from siliconzero.stochastic_inverse import ensemble
from siliconzero.stochastic_demo import MILD
from siliconzero.continuous import Setpoints
from siliconzero.development_demo import fit

def test_rate_endpoints():
    d=Development(); assert np.allclose(d.rate([0,1]),[d.dark_rate,d.clear_rate]); assert np.all(np.diff(d.rate(np.linspace(0,1,101)))>0)

def test_thickness_time():
    d=Development(); a=np.linspace(0,1,25).reshape(5,5); assert np.all(d.thickness(a,0)==100); assert np.all(d.thickness(a,50)>=d.thickness(a,80)); assert np.array_equal(d.opening(a),d.thickness(a)==0)

@pytest.mark.parametrize('kw',[{'seconds':0},{'contrast':.5},{'dark_rate':5},{'midpoint':1},{'thickness_nm':0}])
def test_validation(kw):
    with pytest.raises(ValueError): Development(**kw)

def test_soft_gradients():
    d=Development(); m=np.linspace(.15,.85,8); h=1e-5; p,dm,dt=d.soft(m); assert np.allclose(dm,(d.soft(m+h)[0]-d.soft(m-h)[0])/(2*h),rtol=1e-6); assert np.allclose(dt,(replace(d,seconds=60+h).soft(m)[0]-replace(d,seconds=60-h).soft(m)[0])/(2*h),rtol=1e-6,atol=1e-9)

@pytest.mark.parametrize('name',SENSITIVITIES)
def test_process_sensitivity(name):
    a=np.random.default_rng(42).uniform(.12,.8,(7,8)); k=Kinetics(steps=5); r=Ramp(365.15,381.15); y,J=sensitivities(a,10,k,r,(name,)); assert np.allclose(y,ChemicalSolver(a.shape,10,k,r).forward(a)[2],atol=1e-14)
    h=1e-5 if name not in ('start_k','end_k','seconds') else 1e-3
    def f(delta):
        u,v,x=k,r,a
        if name=='exposure_scale': x=a*(1+delta)
        elif name in ('start_k','end_k'): v=replace(r,**{name:getattr(r,name)+delta})
        else: u=replace(k,**{name:getattr(k,name)+delta})
        return ChemicalSolver(a.shape,10,u,v).forward(x)[2]
    assert np.allclose(J[0],(f(h)-f(-h))/(2*h),rtol=3e-5,atol=2e-8)

def test_uniform_rank_deficient():
    a=np.full((5,5),.3); k=Kinetics(steps=3); r=Ramp(); y=ChemicalSolver(a.shape,10,k,r).forward(a)[2]; _,info=calibrate_uncertainty([dict(exposure=a,measured=y,pitch=10,ramp=r,seconds=60,sigma=.01)],k); assert info['rank']==1 and info['covariance'] is None

def test_mask_gradient():
    c=config_at(20); g=MaskGrid(c.grid.shape,2); t=np.zeros(g.shape,bool);t[12:24,10:26]=True; rs=ensemble(c,231,1,scaled_noise(MILD,20)); p=DevelopmentInverse(t,g,rs,config=c,settings=settings_at(20),kin=Kinetics(steps=4));rng=np.random.default_rng(11);x=rng.uniform(.2,.8,g.parameter_shape);v=rng.normal(size=x.shape);v/=np.linalg.norm(v);_,grad=p.value_grad(x);h=1e-4;actual=(p.value_grad(x+h*v,gradient=False)[0]-p.value_grad(x-h*v,gradient=False)[0])/(2*h);assert np.isclose((grad*v).sum(),actual,rtol=3e-5,atol=2e-8)

def test_trial_replay_time():
    t=np.zeros((128,128),bool);t[24:64,24:44]=True; args=dict(kinetics=Kinetics(steps=4)); a=DevelopmentTrial(t,t,42,MILD,development=Development(seconds=40),**args); b=DevelopmentTrial(t,t,42,MILD,development=Development(seconds=80),**args); _,x=a.expose(Setpoints()); _,y=b.expose(Setpoints()); assert np.all(x<=y) and np.all(a.last_thickness>=b.last_thickness); assert np.array_equal(x,a.expose(Setpoints())[1])

@pytest.mark.parametrize('method',['recipe','joint'])
def test_budget(method):
    t=np.zeros((128,128),bool); t[24:64,24:44]=True; q,r,tr=fit(t,t,190,method,np.eye(5)*.001,1); assert tr['budget']['sampled']==27 and tr['budget']['forward']+tr['budget']['adjoint']==2; assert q.any() and r['perimeter']<=tr['perimeter_cap']

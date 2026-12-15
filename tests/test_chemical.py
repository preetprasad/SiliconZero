import numpy as np
import pytest
from dataclasses import replace
from siliconzero.reaction import Kinetics,solve,neutralize
from siliconzero.chemical_adjoint import Ramp,ChemicalSolver,neutral_adjoint,ChemicalInverse,calibrate,robust_select
from siliconzero.stochastic_inverse import ensemble
from siliconzero.topology_inverse import config_at,settings_at,scaled_noise
from siliconzero.inverse import MaskGrid
from siliconzero.stochastic_demo import MILD
from siliconzero.chemical_demo import fit,BASE,robust_record

@pytest.mark.parametrize('x',[(.3,.8),(.8,.3),(.3,.3),(.3,.300000001)])
def test_neutral_adjoint(x):
    a,q=[np.array([[v]]) for v in x]; ga=np.array([[.7]]); gq=np.array([[-.4]]); da,dq=neutral_adjoint(a,q,.8,ga,gq)
    f=lambda a,q:sum(float((v*w).sum()) for v,w in zip(neutralize(a,q,.8),(ga,gq)))
    h=1e-5
    assert np.allclose(da,(f(a+h,q)-f(a-h,q))/(2*h),atol=1e-7)
    assert np.allclose(dq,(f(a,q+h)-f(a,q-h))/(2*h),atol=1e-7)

@pytest.mark.parametrize('ramp',[Ramp(373.15,373.15),Ramp(365.15,381.15),Ramp(381.15,365.15)])
def test_solver_adjoint(ramp):
    rng=np.random.default_rng(15); a=rng.uniform(.15,.8,(8,10)); q=rng.uniform(.02,.18,a.shape); v=rng.normal(size=a.shape); w=rng.normal(size=a.shape); z=rng.normal(size=a.shape); solver=ChemicalSolver(a.shape,10,Kinetics(steps=6),ramp); A,Q,M,tape=solver.forward(a,q,tape=True); da,dq=solver.adjoint(tape,v); h=1e-5
    f=lambda a,q:float((solver.forward(a,q)[2]*v).sum())
    assert np.isclose((da*w+dq*z).sum(),(f(a+h*w,q+h*z)-f(a-h*w,q-h*z))/(2*h),rtol=2e-6,atol=2e-7)
    assert A.min()>=0 and Q.min()>=0 and M.min()>=0 and M.max()<=1

def test_constant_equivalence():
    a=np.random.default_rng(5).uniform(0,1,(13,15)); k=Kinetics(steps=9)
    for p,q in zip(solve(a,10,k),ChemicalSolver(a.shape,10,k).forward(a)[:3]): assert np.allclose(p,q,atol=2e-14,rtol=2e-14)

@pytest.mark.parametrize('ramp',[Ramp(),Ramp(381.15,365.15)])
def test_time_convergence(ramp):
    a=np.full((20,20),.1);a[4:16,4:16]=.7
    run=lambda n:ChemicalSolver(a.shape,10,Kinetics(steps=n),ramp).forward(a)[2]
    ref=run(128);assert np.linalg.norm(run(16)-ref)<np.linalg.norm(run(4)-ref)

@pytest.mark.parametrize('args',[(329,373),(373,431),(float('nan'),373)])
def test_ramp_validation(args):
    with pytest.raises(ValueError): Ramp(*args)

def test_calibration():
    a=np.full((8,8),.3); k=Kinetics(steps=4,deprotection=.043);r=Ramp();y=ChemicalSolver(a.shape,10,k,r).forward(a)[2];f,info=calibrate([dict(exposure=a,measured=y,pitch=10,ramp=r,seconds=60,sigma=.01)],Kinetics(steps=4),('deprotection',));assert abs(f.deprotection-k.deprotection)<1e-7 and info['rank']==1

def test_pareto_robust():
    r=[dict(objectives=[.8,.8,.8,.5],strict=0,passed=0),dict(objectives=[.7,.7,.7,.4],strict=0,passed=0),dict(objectives=[.7,.9,.9,.7],strict=1,passed=1)];assert robust_select(r)==(2,[0,2])

@pytest.mark.parametrize('ramp',[Ramp(),Ramp(373.15,373.15)])
def test_full_optical_gradient(ramp):
    cfg=config_at(20); g=MaskGrid(cfg.grid.shape,2); t=np.zeros(g.shape,bool);t[12:24,10:26]=True; rs=ensemble(cfg,231,1,scaled_noise(MILD,20)); p=ChemicalInverse(t,g,rs,config=cfg,settings=settings_at(20),kin=Kinetics(steps=4),ramp=ramp);rng=np.random.default_rng(11);x=rng.uniform(.2,.8,g.parameter_shape);v=rng.normal(size=x.shape);v/=np.linalg.norm(v);f,grad=p.value_grad(x);h=1e-4;actual=(p.value_grad(x+h*v,gradient=False)[0]-p.value_grad(x-h*v,gradient=False)[0])/(2*h);assert np.isclose((grad*v).sum(),actual,rtol=2e-5,atol=2e-8)

@pytest.mark.parametrize('method',['recipe','random-joint','adjoint-joint'])
def test_fit_budget(method):
    t=np.zeros((128,128),bool);t[24:64,24:44]=True; m=t.copy(); q,r,tr=fit(t,m,189,method,1);assert tr['budget']['sampled']==27 and tr['budget']['forward']+tr['budget']['adjoint']==2;assert q.any() and r['perimeter']<=tr['perimeter_cap']

def test_resource_guard():
    with pytest.raises(ValueError): ChemicalSolver((1024,1024),10,Kinetics(steps=512))

def test_invalid_fit_method():
    with pytest.raises(ValueError): fit(np.ones((128,128)),np.ones((128,128)),1,'bad',1)

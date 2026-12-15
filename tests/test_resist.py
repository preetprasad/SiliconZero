import numpy as np
import pytest
from siliconzero.resist import Bake,CoupledTrial,balanced_loss,ResistInverse,utility
from siliconzero.topology_inverse import PhysicalTrial,config_at,settings_at,upsample,scaled_noise
from siliconzero.continuous import Setpoints
from siliconzero.stochastic_demo import MILD,STRESS
from siliconzero.stochastic_inverse import ensemble
from siliconzero.inverse import MaskGrid
from siliconzero.core import synthetic_scenario

@pytest.mark.parametrize('kw',[{'seconds':0},{'rate':0},{'loss_s':-1},{'diffusion_nm2_s':-1},{'quadrature':0},{'boundary':'invalid'}])
def test_bake_invalid(kw):
    with pytest.raises(ValueError): Bake(**kw)
@pytest.mark.parametrize('boundary',['periodic','zero'])
def test_adjoint(boundary):
    rng=np.random.default_rng(3); a=rng.uniform(.2,.8,(24,20)); d=rng.normal(size=a.shape); q=rng.normal(size=a.shape); b=Bake(boundary=boundary); h=1e-6
    exact=np.sum(b.adjoint(a,q,10)*d); numerical=np.sum(q*(b.response(a+h*d,10)-b.response(a-h*d,10)))/(2*h)
    assert exact==pytest.approx(numerical,rel=1e-6,abs=1e-7)
@pytest.mark.parametrize('pitch',[5,10,20])
def test_constant(pitch):
    b=Bake(loss_s=0); a=np.full((40,40),.5); assert np.allclose(b.operator(a,pitch),a); assert np.allclose(b.response(a,pitch),1-np.exp(-1.5))
def test_diffusion_impulse():
    b=Bake(loss_s=0); a=np.zeros((64,64)); a[32,32]=1; v=b.operator(a,10); assert v.sum()==pytest.approx(1); assert 0<v[32,33]<v[32,32]<1
    assert v.min()>=0

def test_loss():
    b=Bake(diffusion_nm2_s=0); t=(np.arange(b.quadrature)+.5)*b.seconds/b.quadrature; assert np.allclose(b.operator(np.ones((8,8)),10),np.exp(-b.loss_s*t).mean())
@pytest.mark.parametrize('noise',[MILD,STRESS])
def test_legacy_equivalence(noise):
    t=upsample(synthetic_scenario(42).target,2); a=PhysicalTrial(t,t,4,noise); b=CoupledTrial(t,t,4,noise,bake=Bake(diffusion_nm2_s=0,loss_s=0)); x,y=a.expose(Setpoints()); u,v=b.expose(Setpoints()); assert np.array_equal(x,u); assert np.array_equal(y,v)
def test_balanced_gradient():
    rng=np.random.default_rng(4); t=np.zeros((24,24),bool); t[4:16,4:10]=1; p=rng.uniform(.2,.8,t.shape); d=rng.normal(size=p.shape); v,g=balanced_loss(p,t,10); h=1e-6; assert np.sum(g*d)==pytest.approx((balanced_loss(p+h*d,t,10)[0]-balanced_loss(p-h*d,t,10)[0])/(2*h),rel=1e-5,abs=1e-8)
def test_full_optical_adjoint():
    cfg=config_at(20); t=synthetic_scenario(42).target; grid=MaskGrid(t.shape,2); r=ensemble(cfg,12,1,scaled_noise(MILD,20)); p=grid.initial(t).clip(.2,.8); d=np.random.default_rng(5).normal(size=p.shape); d/=np.linalg.norm(d); b=ResistInverse(t,grid,r,config=cfg,settings=settings_at(20)); _,g=b.value_grad(p); h=1e-5; assert np.sum(g*d)==pytest.approx((b.value_grad(p+h*d,gradient=False)[0]-b.value_grad(p-h*d,gradient=False)[0])/(2*h),rel=2e-5,abs=1e-8)
def test_utility_balances():
    a=dict(iou=.8,cd_within=.8,defects=1,strict=False); assert utility([a])>utility([dict(a,defects=4)]); assert utility([a])>utility([dict(a,cd_within=.2)])

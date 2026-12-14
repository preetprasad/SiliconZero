import numpy as np
import pytest
from siliconzero.inverse import MaskGrid,Objective,InverseProblem,optimise,bayesian_search,biased_mask,mask_audit
from siliconzero.contracts import Disturbance
from siliconzero.optics import ImagingConfig,Illumination,Pupil,abbe,compile_socs


def setup(tile=1,boundary='periodic',risk=0,rank=None):
    target=np.zeros((12,16),bool); target[2:10,4:12]=1; target[4:6,6:8]=0
    grid=MaskGrid(target.shape,tile)
    settings=ImagingConfig(Illumination.poles(.7,4,45),Pupil(coma=.1,astigmatism=.04),boundary,3 if boundary=='zero' else 0)
    p=InverseProblem(target,grid,settings,corners=(Disturbance(-70,.85),Disturbance(0,1),Disturbance(70,1.2)),objective=Objective(risk=risk),rank=rank)
    return p,np.random.default_rng(4).uniform(.2,.8,grid.parameter_shape)

@pytest.mark.parametrize('tile',[1,2])
@pytest.mark.parametrize('boundary',['periodic','zero'])
@pytest.mark.parametrize('risk',[0,12])
@pytest.mark.parametrize('rank',[None,2,4])
def test_adjoint_directional(tile,boundary,risk,rank):
    p,x=setup(tile,boundary,risk,rank); v,g=p.value_grad(x); rng=np.random.default_rng(8)
    for _ in range(3):
        d=rng.normal(size=x.shape); d/=np.linalg.norm(d); eps=1e-5
        numeric=(p.value_grad(x+eps*d,gradient=False)[0]-p.value_grad(x-eps*d,gradient=False)[0])/(2*eps)
        assert abs(numeric-(d*g).sum())<2e-9
    assert p.value_grad(x,gradient=False)[0]==v

@pytest.mark.parametrize('boundary',['periodic','zero'])
def test_forward_matches_abbe(boundary):
    p,x=setup(2,boundary); m=p.grid.expand(x)
    for f,a in p.intensities(x).items(): np.testing.assert_allclose(a,abbe(m,f,p.optics,p.settings),atol=1e-14)

@pytest.mark.parametrize('rank',[1,2,4])
def test_forward_matches_socs(rank):
    p,x=setup(2,'zero',rank=rank); m=p.grid.expand(x)
    for f,a in p.intensities(x).items(): np.testing.assert_allclose(a,compile_socs(m.shape,f,p.optics,p.settings,rank).image(m),atol=1e-14)

@pytest.mark.parametrize('method',['gd','adam'])
def test_optimise(method):
    p,x=setup(2,risk=10); y,r=optimise(p,x,method,20,.1 if method=='adam' else 2.)
    assert r['best_objective']<r['history'][0]; assert r['gradient_calls']==21; assert np.all((y>=0)&(y<=1))
    assert np.isclose(p.value_grad(y)[0],r['best_objective'])
    if method=='gd': assert np.all(np.diff(r['history'])<=1e-13)
    assert p.evaluate(y)['mask_audit']['tile_aligned']


def test_grid_adjoint():
    g=MaskGrid((12,16),2); rng=np.random.default_rng(1); p=rng.random(g.parameter_shape); z=rng.normal(size=g.shape)
    assert np.isclose(np.sum(g.expand(p)*z),np.sum(p*g.reduce(z)))
    np.testing.assert_allclose(g.initial(g.expand(p)),p)


def test_bo_reproducible():
    f=lambda x: float(np.sum((x-[.2,.8])**2))
    a,r=bayesian_search(f,[(0,1),(0,1)],budget=25,seed=7); b,s=bayesian_search(f,[(0,1),(0,1)],budget=25,seed=7)
    assert r==s; np.testing.assert_array_equal(a,b); assert f(a)<.02; assert len(r['history'])==25


def test_risk_bounds_and_nominal():
    p,x=setup(2,risk=0); q=InverseProblem(p.target,p.grid,p.settings,p.optics,p.corners,p.dose,Objective(risk=20)); singles=[InverseProblem(p.target,p.grid,p.settings,p.optics,(c,),p.dose,Objective()).value_grad(x)[0] for c in p.corners]
    assert np.isclose(p.value_grad(x)[0],np.mean(singles)); assert np.mean(singles)<=q.value_grad(x)[0]<=max(singles)


def test_binary_audit():
    g=MaskGrid((8,8),2); a=np.zeros(g.parameter_shape); a[1,1]=1; m=g.binary(a); r=mask_audit(m,2)
    assert r['tile_aligned'] and r['perimeter_pixel_edges']==8 and r['fill_fraction']==.0625
    m[0,0]=1; assert not mask_audit(m,2)['tile_aligned']


def test_bias_family():
    p,x=setup(2); low=biased_mask(p.target,p.grid,-1); high=biased_mask(p.target,p.grid,1)
    assert np.all(high>=low); assert high.mean()>low.mean()

@pytest.mark.parametrize('f',[lambda:MaskGrid((3,4),2),lambda:MaskGrid((2,2),0),lambda:Objective(slope=0),lambda:Objective(risk=-1),lambda:Objective(tv=float('nan')),lambda:bayesian_search(lambda x:0,[(1,0)]),lambda:bayesian_search(lambda x:float('nan'),[(0,1)]),lambda:setup()[0].value_grad(np.full((12,16),1.1)),lambda:optimise(*setup(),method='unknown')])
def test_invalid(f):
    with pytest.raises(ValueError): f()


def test_binary_polish_constraints_and_budget():
    from siliconzero.inverse import BinaryRules,polish_binary
    p,x=setup(2,risk=10); initial=p.grid.initial(p.target); limit=mask_audit(p.grid.binary(initial),2)['perimeter_pixel_edges']+8
    rules=BinaryRules(max_perimeter=limit); y,r=polish_binary(p,initial,rules=rules,budget=40)
    assert r['objective_calls']<=40 and r['best_objective']<=r['history'][0]
    assert np.all((y==0)|(y==1)) and rules.passes(mask_audit(p.grid.binary(y),2))
    assert np.all(np.diff(r['history'])<0)
    with pytest.raises(ValueError): polish_binary(p,initial,rules=BinaryRules(max_perimeter=0))


def test_mask_rules_proxies():
    from siliconzero.inverse import BinaryRules
    a=np.zeros((8,8),bool); a[2:4,2:4]=1; report=mask_audit(a,2)
    assert BinaryRules(max_perimeter=8,max_opening_removed=4).passes(report)
    assert not BinaryRules(max_perimeter=7).passes(report)
    assert not BinaryRules(max_opening_removed=0).passes(report)
    with pytest.raises(ValueError): BinaryRules(max_perimeter=-1)


def test_corrected_mask_engine_and_provenance():
    from siliconzero.inverse import CorrectedMaskBackend
    from siliconzero.core import ProcessEngine
    from siliconzero.contracts import Grid,Scenario,ProcessConfig,ExposureAction,EtchAction
    from siliconzero.provenance import manifest
    from siliconzero.physics import metrics
    p,x=setup(2); mask=p.grid.binary(x); scenario=Scenario(Grid(12,16,20),0,p.target,Disturbance(0,1)); backend=CorrectedMaskBackend(mask,p.settings)
    e=ProcessEngine(ProcessConfig(scenario.grid,p.optics),backend); e.reset(scenario); np.testing.assert_allclose(e.state.intensity,abbe(mask,settings=p.settings),atol=1e-14)
    e.step(ExposureAction(4)); r=e.step(EtchAction(1)); assert r.reward==metrics(p.target,e.state.final)['iou']
    assert 'mask_sha256' in manifest(e)['inputs']['backend_config']
    with pytest.raises(ValueError): backend.mask.setflags(write=True)
    mask[:]=False; assert backend.mask.any()
    with pytest.raises(ValueError): ProcessEngine(ProcessConfig(scenario.grid,p.optics),CorrectedMaskBackend(np.zeros((8,8)))).reset(scenario)

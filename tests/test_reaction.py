import numpy as np
import pytest
from dataclasses import replace
from siliconzero.reaction import Kinetics,neutralize,solve,nested_photons,block_sum,pareto,choose,REFERENCE_THRESHOLD,ReactionTrial,fit
from siliconzero.reaction_demo import convergence,resolution
from siliconzero.core import synthetic_scenario
from siliconzero.topology_inverse import upsample
from siliconzero.inverse import MaskGrid
from siliconzero.stochastic_demo import MILD
from siliconzero.continuous import Setpoints

@pytest.mark.parametrize('a,q',[(.4,.1),(.1,.4),(.3,.3),(0.,.4)])
def test_neutralization(a,q):
    x,y=neutralize(np.array([a]),np.array([q]),3.)
    assert 0<=x[0]<=a and 0<=y[0]<=q
    assert x[0]-y[0]==pytest.approx(a-q)
    if a==q: assert x[0]==pytest.approx(a/(1+3*a))

def test_pure_diffusion_mass_and_nonnegative():
    a=np.zeros((32,32)); a[16,16]=1
    x,q,p=solve(a,10,Kinetics(neutralization=0,acid_loss=0,steps=8))
    assert x.sum()==pytest.approx(1,abs=1e-12) and x.min()>=0 and x.max()<1
    assert q.sum()==pytest.approx(a.size*.08) and np.all((p>=0)&(p<=1))

def test_uniform_no_reaction():
    a=np.full((8,8),.35); k=Kinetics(neutralization=0,acid_loss=0)
    x,q,p=solve(a,10,k); assert np.allclose(x,a) and np.allclose(p,-np.expm1(-.35*k.deprotection*k.seconds))

def test_temperature_monotonic():
    assert np.all(np.array(Kinetics(temperature_k=385).rates())>Kinetics().rates())
    assert 0<REFERENCE_THRESHOLD<1

@pytest.mark.parametrize('kwargs',[{'steps':0},{'temperature_k':0},{'seconds':0},{'neutralization':-1},{'acid_diffusion':float('nan')}])
def test_invalid_kinetics(kwargs):
    with pytest.raises(ValueError): Kinetics(**kwargs)

def test_nested_counts_exact_and_replay():
    a=np.linspace(0,1,64).reshape(8,8); n=nested_photons(a,5,400,42); r=nested_photons(a,5,400,42)
    for f,(c,e) in n.items():
        assert np.array_equal(c,block_sum(n[1][0],f)) and c.sum()==n[1][0].sum() and np.array_equal(c,r[f][0]); assert e.mean()==pytest.approx(n[1][1].mean())

def test_nested_poisson_mean_variance():
    a=np.full((256,256),.5); n=nested_photons(a,5,400,4); e=n[4][1]; assert abs(e.mean()-.5)<.003 and abs(e.var()-.00125)<.00013

def test_pareto_selection():
    v=[(.5,.5,.5),(.6,.5,.5),(.4,.8,.5),(.6,.5,.5)]; assert pareto(v)==[1,2,3]
    records=[dict(objectives=x,strict=int(i==2),passed=0) for i,x in enumerate(v)]; assert choose(records)[0]==2

def test_convergence():
    r=convergence(); assert all(a['relative_l2']>b['relative_l2'] for a,b in zip(r,r[1:])); assert r[-1]['relative_l2']<.0001

def test_trial_replay():
    t=upsample(synthetic_scenario(42).target,2); k=Kinetics(steps=4); a=ReactionTrial(t,t,4,MILD,kinetics=k).assess(Setpoints(),(1,)); b=ReactionTrial(t,t,4,MILD,kinetics=k).assess(Setpoints(),(1,)); assert a==b

def test_fit_budget_and_constraint():
    t=upsample(synthetic_scenario(42).target,2); g=MaskGrid((128,128),4); m=g.binary(g.initial(t)); q,r,tr=fit(t,m,42,True,1,Kinetics(steps=3)); assert tr['recipes']==30 and tr['selected'] in tr['front'] and r['perimeter']<=tr['perimeter_cap']; assert q.shape==t.shape

def test_resolution_counts():
    t=synthetic_scenario(42).target; g=MaskGrid((64,64),2); rows,c=resolution(t,g.binary(g.initial(t)),42); assert len(rows)==9 and c>0 and {r['pitch'] for r in rows}=={5,10,20}

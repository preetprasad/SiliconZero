import numpy as np
import pytest
from dataclasses import replace
import copy

torch=pytest.importorskip('torch')
from siliconzero.robust import (coarse,Sensor,HistoryEnv,HistoryObservation,OBS_SIZE,RiskConfig,RiskPPO,risk_returns,dual_update,randomized,schedule,seed_for,train)
from siliconzero.robust_demo import control_features,fit_ridge,RidgeController,rollout
from siliconzero.risk import lower_cvar
from siliconzero.stochastic_demo import MILD,STRESS
from siliconzero.stochastic import NoiseConfig
from siliconzero.learning import seed_for as old_seed

@pytest.fixture
def env():
    torch.set_num_threads(1)
    t=np.zeros((64,64),bool); t[10:40,10:20]=1; t[10:40,35:45]=1
    return HistoryEnv(t,t)

def test_coarse_conserves_area():
    a=np.random.default_rng(9).random((64,64)); assert coarse(a).mean()==pytest.approx(a.mean(),abs=1e-7)

@pytest.mark.parametrize('shape',[(32,32),(64,63),(64,64,1)])
def test_coarse_shape(shape):
    with pytest.raises(ValueError): coarse(np.zeros(shape))

@pytest.mark.parametrize('kwargs',[{'blur_px':-1},{'read_sd':float('nan')},{'read_sd':6}])
def test_sensor_validation(kwargs):
    with pytest.raises(ValueError): Sensor(**kwargs)

def test_sensor_identity():
    a=np.zeros((64,64)); a[:8,:8]=1; b=Sensor(0,0).measure(a,1); assert b[0,0]==1 and b.sum()==1

def test_sensor_replay_and_noise():
    a=np.full((64,64),.5); s=Sensor(1.5,.03); x=s.measure(a,2); np.testing.assert_array_equal(x,s.measure(a,2)); assert not np.array_equal(x,s.measure(a,3)); assert np.all((x>=0)&(x<=1))

def test_sensor_does_not_change_physics(env):
    p=lambda o:4 if o.stage==0 else 1
    assert rollout(env,p,123,STRESS,Sensor(0,0))==rollout(env,p,123,STRESS,Sensor(2,.1))

def test_history_observation(env):
    o=env.reset(1,STRESS); assert o.vector().shape==(OBS_SIZE,); assert not o.history[2].any(); assert o.valid().sum()==5
    o1,*_=env.step(4); assert o1.stage==1 and o1.valid().sum()==3 and o1.history[2].any(); np.testing.assert_array_equal(o.history[:2],o1.history[:2]); assert not o.history[2].any()
    o2,*_=env.step(1); assert not o2.valid().any(); np.testing.assert_array_equal(o1.history,o2.history); assert set(vars(o1))=={'base','history'}
    with pytest.raises(ValueError): o1.history[0,0,0]=1

def test_pre_exposure_is_seed_independent(env):
    a=env.reset(1,STRESS).vector(); b=env.reset(2,MILD).vector(); np.testing.assert_array_equal(a,b)

def test_observation_validation(env):
    o=env.reset(1)
    with pytest.raises(ValueError): HistoryObservation(o.base,np.zeros((3,7,8)))

def test_risk_mean_matches_cvar():
    x=np.array([.1,.2,.4,.8,.9]); c=RiskConfig(alpha=.3,tail_weight=1); u,_,_=risk_returns(x,[0]*5,[True]*5,[0,0],c); assert u.mean()==pytest.approx(lower_cvar(x,.3))

def test_costs_and_dual():
    c=RiskConfig(); x=np.array([.8,.8,.95]); u,costs,_=risk_returns(x,[0,2,0],[False,False,True],[.4,.3],c); assert u[0]-u[1]==pytest.approx(.4); assert costs.tolist()==[[0,1],[1,1],[0,0]]; assert np.all(dual_update([.2,.2],costs,c)>[.2,.2]); assert np.all(dual_update([0,0],np.zeros((2,2)),c)==0); assert np.all(dual_update([2,2],np.ones((2,2)),c)==2)

@pytest.mark.parametrize('kwargs',[{'alpha':0},{'tail_weight':1.1},{'dual_cap':0},{'rejection_limit':-1}])
def test_risk_validation(kwargs):
    with pytest.raises(ValueError): RiskConfig(**kwargs)

def test_randomization_reproducible_and_varied():
    a=np.random.default_rng(1); b=np.random.default_rng(1); x=[randomized(a) for _ in range(10)]; assert x==[randomized(b) for _ in range(10)]; assert len({v[0].focus_sd_nm for v in x})==10; assert all(80<=v[0].photons_per_unit<=500 for v in x)

def test_curriculum_controlled_schedule():
    a=np.random.default_rng(1); b=np.random.default_rng(1); x=[schedule(i,20,a,True) for i in range(20)]; y=[schedule(i,20,b,False) for i in range(20)]; assert [z[0] for z in x[:10]]==['quiet']*5+['mild']*5; assert x[10:]==y[10:]; assert all(z[0]=='randomized' for z in y)

def test_seed_namespace():
    sets=[{seed_for(p,0,i,j) for i in range(12) for j in range(4)} for p in ('train','validation','test','baseline')]; sets.append({old_seed('test',0,i,j) for i in range(12) for j in range(4)}); assert len(set.union(*sets))==sum(map(len,sets))

@pytest.mark.parametrize('robust',[False,True])
def test_training_and_exact_partial_resume(env,tmp_path,robust):
    es=[('test',env)]; path=tmp_path/'r.pt'; full,fs=train(es,9,19,robust,batch=8); part,ps=train(es,9,19,robust,batch=8,stop=11,path=path); assert len(part.pending)==3 and part.updates>0
    resumed,rs=train(es,9,19,robust,batch=8,resume=path,path=path); assert fs==rs; assert full.updates==resumed.updates; np.testing.assert_array_equal(full.dual,resumed.dual); assert all(torch.equal(a,b) for a,b in zip(full.net.parameters(),resumed.net.parameters())); assert torch.equal(full.generator.get_state(),resumed.generator.get_state()); assert full.rng.bit_generator.state==resumed.rng.bit_generator.state
    for k,v in full.opt.state_dict()['state'].items():
        for name,value in v.items(): assert torch.equal(value,resumed.opt.state_dict()['state'][k][name])
    assert not resumed.pending; assert any(not torch.equal(a,b) for a,b in zip(full.net.parameters(),RiskPPO(9,robust).net.parameters()))

def test_resume_rejects_mismatch(env,tmp_path):
    p=tmp_path/'r.pt'; train([('x',env)],1,8,stop=3,path=p)
    with pytest.raises(ValueError): train([('x',env)],1,9,resume=p)
    with pytest.raises(ValueError): train([('changed',env)],1,8,resume=p)

def test_policy_action_mask(env):
    a=RiskPPO(1); o=env.reset(1); assert all(o.valid()[a.act(o,True)[0]] for _ in range(10)); o,*_=env.step(4); assert all(o.valid()[a.act(o,True)[0]] for _ in range(10)); o,*_=env.step(1)
    with pytest.raises(ValueError): a.act(o)

def test_ridge_baseline(env):
    w,n=fit_ridge([('x',env)],trials=2); assert n==30; p=RidgeController(w,4); o=env.reset(1); assert p(o)==4; o,*_=env.step(4); assert np.isfinite(control_features(o)).all() and o.valid()[p(o)]

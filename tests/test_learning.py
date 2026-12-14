import numpy as np
import pytest
torch=pytest.importorskip("torch")
from siliconzero.learning import (ManufacturingEnv, PublicObservation, Replay, DQN, PPO, Tabular, seed_for, checkpoint, load_policy, OBS_SIZE)
from siliconzero.learning_demo import train, rollout, curriculum, fixed
from siliconzero.stochastic_demo import MILD, STRESS
from siliconzero.stochastic import NoiseConfig

@pytest.fixture
def env():
    torch.set_num_threads(1)
    t=np.zeros((64,64),bool); t[10:40,10:20]=1; t[10:40,35:45]=1
    return ManufacturingEnv(t,t)

def test_env_sequence(env):
    o=env.reset(17,MILD); assert o.stage==0 and o.area==7 and o.valid().sum()==5
    assert o.vector().shape==(OBS_SIZE,) and o.vector().sum()==5
    o,r,d,info=env.step(4); assert o.stage==1 and r==0 and not d and not info and o.valid().sum()==3
    o,r,d,info=env.step(1); assert d and not o.valid().any()
    assert r==pytest.approx(info['iou']-.03*min(info['defects'],5)+.1*info['passed'])
    with pytest.raises(RuntimeError): env.step(0)

@pytest.mark.parametrize('bad',[-1,5,True,1.2])
def test_invalid_exposure(env,bad):
    o=env.reset(1)
    with pytest.raises(ValueError): env.step(bad)
    assert env.observation==o

@pytest.mark.parametrize('bad',[3,4,-1,True])
def test_invalid_etch(env,bad):
    env.reset(1); o,*_=env.step(4)
    with pytest.raises(ValueError): env.step(bad)
    assert env.observation==o

def test_private_state_not_observed(env):
    a=env.reset(1,STRESS); b=env.reset(2,STRESS)
    assert a==b
    assert set(vars(a))=={'stage','dose','area','target_bin','mask_bin'}

def test_repeat_rollout(env):
    assert rollout(env,fixed(4,1),2,MILD)==rollout(env,fixed(4,1),2,MILD)

def test_seed_partitions():
    p=[{seed_for(s,r,i,j) for r in (0,71,72,73) for i in range(10) for j in range(4)} for s in ('train','validation','test')]
    assert len(set.union(*p))==sum(map(len,p))
    assert seed_for('train',71,1)==seed_for('train',71,1)

def test_curriculum():
    rng=np.random.default_rng(1)
    assert curriculum(0,100,rng)[1]==NoiseConfig()
    assert curriculum(25,100,rng)[1]==MILD
    assert {curriculum(i,100,rng)[0] for i in range(50,100)}=={'stress','mild'}

def test_replay(env):
    a=env.reset(5); b,r,d,_=env.step(4); c,r2,d2,_=env.step(1)
    replay=Replay(2); replay.add(a,4,r,b,d); replay.add(b,1,r2,c,d2); replay.add(a,4,r,b,d)
    assert len(replay)==2
    x,act,reward,y,done,valid=replay.sample(2,np.random.default_rng(1))
    assert x.shape==(2,OBS_SIZE) and valid.shape==(2,5) and done.sum()==1
    with pytest.raises(ValueError): replay.add(b,4,r2,c,True)

@pytest.mark.parametrize('cls',[DQN,PPO])
def test_checkpoint(env,tmp_path,cls):
    a=cls(42); path=tmp_path/'policy.pt'; checkpoint(a,path,{'seed':42}); p,meta=load_policy(path)
    assert meta=={'seed':42}
    for ob in [env.reset(1),env.step(4)[0]]:
        act=a.act(ob); act=act[0] if isinstance(a,PPO) else act
        assert p(ob)==act and ob.valid()[act]

@pytest.mark.parametrize('method',['dqn','ppo','tabular'])
def test_training_changes_policy(env,method):
    agent,h=train(method,[env],7,40)
    assert h['updates']>0 and sum(h['regimes'].values())==40
    assert np.isfinite(h['trace'][-1]['reward'])
    if method!='tabular':
        init=(DQN if method=='dqn' else PPO)(7)
        assert any(not torch.equal(a,b) for a,b in zip(agent.net.parameters(),init.net.parameters()))
    else: assert any(np.any(v) for v in agent.q.values())

@pytest.mark.parametrize('method',['dqn','ppo','tabular'])
def test_training_repeatability(env,method):
    a,h=train(method,[env],8,36); b,j=train(method,[env],8,36)
    assert h==j
    if method!='tabular': assert all(torch.equal(x,y) for x,y in zip(a.net.parameters(),b.net.parameters()))
    else: assert all(np.array_equal(a.q[k],b.q[k]) for k in a.q)

@pytest.mark.parametrize('cls',[DQN,PPO,Tabular])
def test_terminal_policy_rejected(env,cls):
    env.reset(1); env.step(4); o,*_=env.step(1)
    with pytest.raises(ValueError): cls(1).act(o)

def test_tabular_unseen_inference_no_mutation(env):
    agent=Tabular(1); o=env.reset(1); assert agent.act(o)==0 and not agent.q

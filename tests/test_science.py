import numpy as np
import pytest
torch = pytest.importorskip("torch")
from siliconzero.science import (generate_designs,verify_designs,digest,fresh_seed,AblatedEnv,collapse,grouped_bootstrap,Ledger,fit_model,ModelController,rollout,fixed)
from siliconzero.science_demo import train, summarize, oracle
from siliconzero.robust import Sensor
from siliconzero.stochastic import NoiseConfig


def test_generator_reproducibility_and_groups():
    a,r=generate_designs(); b,s=generate_designs(); assert r==s and len(a)==48
    assert all(np.array_equal(a[k],b[k]) for k in a)
    split=verify_designs(a,r); assert [len(split[p]) for p in ('train','validation','test')]==[12,4,8]
    assert len({x['sha256'] for x in r})==48

@pytest.mark.parametrize('corrupt',['hash','group','duplicate','partition','prior'])
def test_design_integrity(corrupt):
    a,r=generate_designs(); prior=[]
    if corrupt=='hash': r[0]['sha256']='bad'
    if corrupt=='group': r[1]['partition']='test' if r[0]['partition']!='test' else 'train'
    if corrupt=='duplicate': a[r[1]['sample']]=a[r[0]['sample']]; r[1]['sha256']=r[0]['sha256']
    if corrupt=='partition':
        for x in r: x['partition']='train'
    if corrupt=='prior': prior=[r[0]['sha256']]
    with pytest.raises(ValueError): verify_designs(a,r,prior)

@pytest.mark.parametrize('mode',['full','no-metrology','coarse'])
def test_observation_ablation_does_not_change_physics(mode):
    a,_=generate_designs(6); t=next(iter(a.values())); full=AblatedEnv(t,t); e=AblatedEnv(t,t,mode)
    x=e.reset(19); y=full.reset(19); assert np.array_equal(x.base.vector(),y.base.vector())
    x,_,_,_=e.step(4); y,_,_,_=full.step(4)
    if mode=='full': np.testing.assert_array_equal(x.vector(),y.vector())
    else: assert not x.history[2].any()
    if mode=='coarse': assert not x.history.any()
    assert e.step(1)[3]==full.step(1)[3]


def test_seed_namespaces_disjoint():
    ss=[fresh_seed(p,s,i,j) for p in ('train','test','validation','model') for s in (91,92) for i in range(8) for j in range(3)]; assert len(set(ss))==len(ss)


def test_exact_collapse():
    c=collapse([{'actions':[4,1]}]*5); assert c['fixed'] and c['entropy_bits']==0 and c['dominant_fraction']==1


def test_mixed_collapse():
    c=collapse([{'actions':[4,1]},{'actions':[0,2]}]); assert not c['fixed'] and c['entropy_bits']==1 and c['dominant_fraction']==.5

@pytest.mark.parametrize('r',[[],[{'actions':[5,1]}],[{'actions':[0,3]}],[{'actions':[0]}]])
def test_bad_collapse(r):
    with pytest.raises(ValueError): collapse(r)


def test_group_bootstrap_constant():
    r=grouped_bootstrap(np.full((4,8),.2)); assert np.allclose(r['interval'],[.2,.2]); assert r['designs']==4


def test_group_bootstrap_replay():
    a=np.arange(24).reshape(4,6); assert grouped_bootstrap(a)==grouped_bootstrap(a)
    assert grouped_bootstrap(a)['interval'][0]<a.mean()<grouped_bootstrap(a)['interval'][1]


def test_budget_guard():
    l=Ledger(2); l.charge(); l.charge()
    with pytest.raises(RuntimeError): l.charge()


def test_supervised_budget_and_inference():
    a,_=generate_designs(6); t=next(iter(a.values())); e=AblatedEnv(t,t)
    w,n=fit_model([('a',e)],15,91); assert n==15 and np.isfinite(w).all()
    p=ModelController(w,4); o=e.reset(2); assert p(o)==4; o,*_=e.step(4); assert 0<=p(o)<3
    with pytest.raises(ValueError): fit_model([('a',e)],16,91)


def test_repeat_actual_neural_training():
    torch.set_num_threads(1); a,_=generate_designs(6); t=next(iter(a.values())); envs=[('x',AblatedEnv(t,t))]
    x,trace,n=train(envs,91,8,True); y,tr2,n2=train(envs,91,8,True)
    assert trace==tr2 and n==n2==8
    assert all(torch.equal(v,y.net.state_dict()[k]) for k,v in x.net.state_dict().items())


def test_rollout_guard_and_oracle():
    a,_=generate_designs(6); t=next(iter(a.values())); e=AblatedEnv(t,t)
    rows,n=oracle([('x',e)],2); assert n==90 and len(rows)==6
    for r in rows:
        assert len(r['candidates'])==15 and r['passed']==any(x['passed'] for x in r['candidates'])
        assert r['max_iou']==max(x['iou'] for x in r['candidates'])


def test_summary_respects_policy_seed():
    rows=[dict(sample='a',policy_seed=s,iou=x,passed=False,defects=1) for s,x in [(1,.4),(1,.8),(2,.6),(2,.9)]]
    r=summarize(rows); assert r['lower_cvar']==.5 and r['trials']==4

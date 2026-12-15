import json
import numpy as np
import pytest
from siliconzero.continuous import Setpoints,Trial,candidates,scan,select
from siliconzero.core import synthetic_scenario
from siliconzero.contracts import ProcessConfig,ExposureAction,EtchAction,DOSES
from siliconzero.stochastic import NoiseConfig,make_engine
from siliconzero.stochastic_demo import SETTINGS,MILD,STRESS
from siliconzero.release import registry,verify_registry,safe_path,simulate,load_sample,audit_continuous
from siliconzero.cli import main

@pytest.mark.parametrize('kw',[{'dose':0.64},{'dose':1.61},{'focus_nm':121},{'x_nm':-21},{'y_nm':float('nan')},{'dose':True}])
def test_invalid_control(kw):
    with pytest.raises(ValueError): Setpoints(**kw)

@pytest.mark.parametrize('noise',[NoiseConfig(),MILD,STRESS])
def test_legacy_equivalence(noise):
    a=synthetic_scenario(42).target; t=Trial(a,a,123,noise)
    for i,d in enumerate(DOSES):
        for j,r in enumerate(t.assess(Setpoints(d),arrays=True)):
            e=make_engine(a,a,ProcessConfig(),SETTINGS,noise,123)
            e.step(ExposureAction(i)); e.step(EtchAction(j))
            np.testing.assert_array_equal(r['arrays']['printed'],e.state.final)
            np.testing.assert_array_equal(r['arrays']['opening'],e.state.opening)

@pytest.mark.parametrize('power',[1,4,5])
def test_nested_candidates(power):
    l,d,j=candidates(power); assert d[:len(l)]==l and j[:len(d)]==d
    assert len(j)==len(d)+2**power and candidates(power)==(l,d,j)
    assert len(set(j))==len(j)

def test_seeded_replay():
    t=synthetic_scenario(3).target; a=Trial(t,t,4,MILD); c=Setpoints(1.18,45,7,-4)
    x=a.assess(c,arrays=True); a.assess(Setpoints(.8)); y=a.assess(c,arrays=True)
    for r,s in zip(x,y):
        assert r['iou']==s['iou']; np.testing.assert_array_equal(r['arrays']['printed'],s['arrays']['printed'])
    assert a.exposures==3 and a.recipes==9

def test_focus_and_overlay_correction():
    t=synthetic_scenario(42).target; a=Trial(t,t,123,NoiseConfig(focus_sd_nm=10,overlay_sd_nm=2)); b=Trial(t,t,0)
    r=a.r; c=Setpoints(1.6,-r.disturbance.focus_nm,-r.overlay_xy_nm[0],-r.overlay_xy_nm[1]); ia,pa=a.expose(c); ib,pb=b.expose(Setpoints())
    np.testing.assert_array_equal(ia,ib); np.testing.assert_array_equal(pa,pb)

def test_nested_iou():
    t=synthetic_scenario(42).target; a=Trial(t,t,1); l,d,j=candidates(1); r=scan(a,j)
    assert select(r[:len(l)*3])['iou']<=select(r[:len(d)*3])['iou']<=select(r)['iou']

def test_select_objectives():
    a=dict(iou=.95,defects=1,passed=False); b=dict(iou=.90,defects=0,passed=True)
    assert select([a,b])==a and select([a,b],'acceptance')==b and select([a,b],'utility')==b

def test_registry_integrity(tmp_path):
    p=tmp_path/'mvp01'; p.mkdir(); f=p/'x.txt'; f.write_text('hello'); reg=registry(tmp_path)
    assert verify_registry(tmp_path,reg)['verified']; f.write_text('world'); assert not verify_registry(tmp_path,reg)['verified']; f.unlink(); assert not verify_registry(tmp_path,reg)['verified']

def test_registry_extra_file(tmp_path):
    p=tmp_path/'mvp01'; p.mkdir(); (p/'a').write_text('x'); r=registry(tmp_path); (p/'b').write_text('y'); assert not verify_registry(tmp_path,r)['verified']

@pytest.mark.parametrize('path',['../x','/etc/passwd','mvp01/../../x'])
def test_safe_paths(tmp_path,path):
    with pytest.raises(ValueError): safe_path(tmp_path,path)

def test_simulation_api():
    a=synthetic_scenario(2).target; r=simulate(a,a,control=Setpoints(1.3),seed=3,noise=MILD); assert r['arrays']['printed'].shape==a.shape; assert 0<=r['iou']<=1

def test_cli_registry(tmp_path,capsys):
    p=tmp_path/'mvp01'; p.mkdir(); (p/'x').write_text('abc'); assert main(['--results',str(tmp_path),'registry'])==0; capsys.readouterr(); assert main(['--results',str(tmp_path),'verify'])==0; assert json.loads(capsys.readouterr().out)['verified']

def test_load_sample():
    t,m,row=load_sample('results','sz09_d000_t0'); assert t.shape==m.shape==(64,64) and row['partition']=='test'
    with pytest.raises(ValueError): load_sample('results','unknown')

def test_archived_candidate_audit():
    from pathlib import Path
    p=Path('results/mvp10'); r=json.loads((p/'continuous.json').read_text()); c=json.loads((p/'candidates.json').read_text()); a=audit_continuous(r,c)
    assert a['verified'] and a['candidate_count']==r['counts']['diagnostic_recipes']
    c[0]['candidates'][0]['passed']=not c[0]['candidates'][0]['passed']; assert not audit_continuous(r,c)['verified']

def test_registry_relative_root(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path); p=tmp_path/'results'/'mvp01'; p.mkdir(parents=True); (p/'a').write_text('a')
    assert verify_registry('results',registry('results'))['verified']

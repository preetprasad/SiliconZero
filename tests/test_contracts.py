import numpy as np
import pytest
from siliconzero.contracts import *
from siliconzero.core import ProcessEngine, ReferenceBackend, synthetic_scenario
from siliconzero.experiment import Episode
from siliconzero.physics import aerial, metrics
from siliconzero.provenance import manifest
from siliconzero.verification import topology, Acceptance, process_window

@pytest.mark.parametrize('args',[(0,64,20),(64,0,20),(True,64,20),(64,64,0),(64,64,float('nan')),(3.2,64,20)])
def test_grid_rejects(args):
    with pytest.raises(ValueError): Grid(*args)

@pytest.mark.parametrize('focus,dose',[(float('nan'),1),(0,0),(0,-1),(0,float('inf'))])
def test_invalid_disturbance(focus,dose):
    with pytest.raises(ValueError): Disturbance(focus,dose)

def test_grid_units_match():
    with pytest.raises(ValueError): ProcessConfig(Grid(pixel_nm=10))

@pytest.mark.parametrize('v',[-1,5,True,1.5])
def test_exposure_invalid(v):
    with pytest.raises(ValueError): ExposureAction(v)

@pytest.mark.parametrize('v',[-1,3,False,1.5])
def test_etch_invalid(v):
    with pytest.raises(ValueError): EtchAction(v)

def test_array_isolation():
    a=np.ones((4,4),bool); s=Scenario(Grid(4,4),0,a,Disturbance(0,1))
    a[:]=False
    assert s.target.all()
    with pytest.raises(ValueError): s.target[0,0]=False
    with pytest.raises(ValueError): s.target.setflags(write=True)

@pytest.mark.parametrize('a',[np.zeros((4,4)),np.full((4,4),2),np.full((4,4),np.nan),np.ones((3,4))])
def test_bad_target(a):
    with pytest.raises(ValueError): Scenario(Grid(4,4),0,a,Disturbance(0,1))

def test_state_contract():
    s=synthetic_scenario(0)
    with pytest.raises(ValueError): WaferState(s,np.ones((64,64)),stage=Stage.ETCH)
    with pytest.raises(ValueError): WaferState(s,np.ones((2,2)))

def test_lifecycle_and_wrong_action_atomic():
    e=ProcessEngine()
    with pytest.raises(RuntimeError): e.step(ExposureAction(1))
    o=e.reset(synthetic_scenario(1)); assert o.encode().tolist()==[0,o.family,5,7]
    with pytest.raises(ValueError): e.step(EtchAction(0))
    assert e.state.stage==Stage.EXPOSURE
    t=e.step(ExposureAction(4)); assert not t.terminated and t.reward==0
    assert t.observation.encode()[2]==4
    with pytest.raises(ValueError): e.step(ExposureAction(1))
    t=e.step(EtchAction(1)); assert t.terminated and not t.truncated
    assert t.observation.stage==Stage.COMPLETE
    with pytest.raises(RuntimeError): e.step(EtchAction(1))
    e.reset(synthetic_scenario(2)); assert e.state.final is None

def test_backend_injection():
    class Transparent(ReferenceBackend):
        model_id='test-transparent'
        def image(self,scenario,config): return np.ones(scenario.grid.shape)
    e=ProcessEngine(backend=Transparent()); e.reset(synthetic_scenario(0)); e.step(ExposureAction(0))
    assert e.state.opening.all() and manifest(e)['inputs']['model_id']=='test-transparent'

def test_observation_not_privileged():
    s=synthetic_scenario(10); e=ProcessEngine(); a=e.reset(s)
    b=e.reset(Scenario(s.grid,s.family,s.target,Disturbance(50,.9)))
    assert a==b and set(vars(a))=={'stage','family','exposure_index','area_bin'}
    a.encode()[:]=99; assert e.observe().encode()[0]==0

@pytest.mark.parametrize('seed',[0,1,2,42,10000,10199])
def test_exhaustive_action_parity(seed):
    for a in range(5):
        for b in range(3):
            legacy=Episode(seed); e=ProcessEngine(); e.reset(synthetic_scenario(seed))
            np.testing.assert_array_equal(e.state.intensity,legacy.intensity)
            old,_,_=legacy.step(a); t=e.step(ExposureAction(a))
            assert tuple(t.observation.encode())==old
            np.testing.assert_array_equal(e.state.opening,legacy.opening)
            _,r,_=legacy.step(b); result=e.step(EtchAction(b))
            assert result.reward==r
            np.testing.assert_array_equal(e.state.final,legacy.final)

def test_optics_analytic_sinusoid():
    # Closed form DC and ±f terms for in-band sinusoidal amplitude mask.
    n=64; x=np.arange(n); f=3/(n*20); focus=150.
    a=np.tile(.5+.3*np.cos(2*np.pi*3*x/n),(n,1))
    expected=np.tile(np.abs(.5+.3*np.cos(2*np.pi*3*x/n)*np.exp(-1j*np.pi*193*focus*f*f))**2,(n,1))
    np.testing.assert_allclose(aerial(a,focus),expected,atol=1e-12)

def test_provenance_reproducible_and_action_sensitive():
    e=ProcessEngine(); e.reset(synthetic_scenario(7)); before=manifest(e)
    e.step(ExposureAction(4)); e.step(EtchAction(1)); a=manifest(e)
    e.reset(synthetic_scenario(7)); e.step(ExposureAction(4)); e.step(EtchAction(1)); assert manifest(e)==a
    assert before['input_sha256']==a['input_sha256'] and before['run_sha256']!=a['run_sha256']
    e.reset(synthetic_scenario(8)); assert manifest(e)['input_sha256']!=a['input_sha256']

def test_topology_merge():
    t=np.zeros((7,7),bool); t[2,1:3]=1; t[2,4:6]=1; p=t.copy(); p[2,3]=1
    assert topology(t,p)['merged_components']==1
    assert not Acceptance(.5).passes(metrics(t,p),topology(t,p))

def test_topology_split_missing_extra():
    t=np.zeros((7,7),bool); t[2,1:6]=1; t[5,1]=1; p=t.copy(); p[2,3]=0; p[5,1]=0; p[6,6]=1
    r=topology(t,p); assert (r['split_components'],r['missing_components'],r['extraneous_components'])==(1,1,1)

def test_empty_print_and_exact():
    t=np.eye(3,dtype=bool); assert topology(t,np.zeros_like(t))['missing_components']==3
    assert Acceptance().passes(metrics(t,t),topology(t,t))

def test_window_cartesian_and_nonmutation():
    e=ProcessEngine(); s=synthetic_scenario(0); e.reset(s); before=e.state
    args=(e,s,ExposureAction(4),EtchAction(1),[-100,0,100],[.8,1,1.2])
    a=process_window(*args); assert a==process_window(*args)
    assert a['corner_count']==9 and 0<=a['passing_fraction']<=1 and e.state is before
    assert a['worst_iou']==min(c['geometry']['iou'] for c in a['corners'])
    with pytest.raises(ValueError): process_window(e,s,ExposureAction(4),EtchAction(1),[0,0],[1])

def test_demo_reproducibility():
    from siliconzero.demo import run
    a=run(); assert a==run() and a['process_window']['corner_count']==25
    assert a['geometry']['iou']==a['rewards'][-1]

def test_bad_backend_output_preserves_state():
    class Broken(ReferenceBackend):
        def develop(self,*args): return np.ones((1,1))
    e=ProcessEngine(backend=Broken()); e.reset(synthetic_scenario(42)); before=e.state
    with pytest.raises(ValueError): e.step(ExposureAction(1))
    assert e.state is before

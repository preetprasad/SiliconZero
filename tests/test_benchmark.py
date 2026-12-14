import json
from pathlib import Path
import numpy as np
import pytest
from PIL import Image
from siliconzero.datasets import Dataset,build_manifest,design_split,digest
from siliconzero.benchmetrics import binary,edge_midpoints,edge_placement,process_variation,lithography_metrics
from siliconzero.budget import BudgetOracle,equal_budget
from siliconzero.inverse import InverseProblem,MaskGrid
from siliconzero.openilt_adapter import run_openilt
from siliconzero.benchmark_demo import fixtures

def png(path,a): Image.fromarray(np.asarray(a,dtype=np.uint8)).save(path)

@pytest.fixture
def native(tmp_path):
    ids=fixtures(tmp_path); m=build_manifest(tmp_path,'SyntheticFixture',design_ids=ids,pixel_nm=20,source='synthetic-test')
    return tmp_path,ids,m

def test_manifest_roundtrip(native):
    root,ids,m=native; d=Dataset(root,json.loads(json.dumps(m))); assert d.verify()==20
    s=d.load(next(iter(ids))); assert set(s)=={'glp','target','pixelILT'} and s['target'].shape==(64,64) and not s['target'].flags.writeable
    assert m['integrity']=='local-snapshot-only' and m['source']=='synthetic-test'

def test_checksum_verified(native):
    root,ids,m=native; checks={e['path']:e['sha256'] for s in m['samples'] for e in s['files'].values()}
    assert build_manifest(root,'s',design_ids=ids,pixel_nm=20,expected_hashes=checks)['integrity']=='matched-supplied-checksums'
    checks.pop(next(iter(checks)))
    with pytest.raises(ValueError,match='checksum'): build_manifest(root,'s',design_ids=ids,pixel_nm=20,expected_hashes=checks)

@pytest.mark.parametrize('role',['glp','target','pixelILT'])
def test_corruption(native,role):
    root,_,m=native; s=m['samples'][0]; p=root/s['files'][role]['path']; p.write_bytes(p.read_bytes()+b'changed')
    with pytest.raises(ValueError,match='integrity'): Dataset(root,m).load(s['id'])

def test_unpaired(native):
    root,ids,m=native; (root/m['samples'][0]['files']['target']['path']).unlink()
    with pytest.raises(ValueError,match='unpaired'): build_manifest(root,'s',pixel_nm=20)

def test_no_resize(native):
    root,_,m=native; png(root/m['samples'][0]['files']['pixelILT']['path'],np.zeros((4,8)))
    with pytest.raises(ValueError,match='shape'): build_manifest(root,'s',pixel_nm=20)

def test_soft_mask_allowed(native):
    root,_,m=native; png(root/m['samples'][0]['files']['pixelILT']['path'],np.full((64,64),128))
    a=Dataset(root,build_manifest(root,'s',pixel_nm=20)).load(m['samples'][0]['id'])['pixelILT']; assert np.allclose(a,128/255)

def test_soft_target_rejected(native):
    root,_,m=native; png(root/m['samples'][0]['files']['target']['path'],np.full((64,64),128))
    with pytest.raises(ValueError,match='binary'): build_manifest(root,'s',pixel_nm=20)

def test_path_traversal(native):
    root,_,m=native; s=m['samples'][0]; s['files']['glp']['path']='../escape.glp'
    with pytest.raises(ValueError,match='Unsafe'): Dataset(root,m).load(s['id'])

def test_group_split(native):
    _,_,m=native; a=design_split(m); assert a==design_split(m)
    assert [len(a[k]['designs']) for k in a]==[6,2,2]
    assert [len(a[k]['samples']) for k in a]==[12,4,4]
    assert sum(len(v['samples']) for v in a.values())==len(set(s for v in a.values() for s in v['samples']))==20
    assert len(set(g for v in a.values() for g in v['designs']))==10

def test_missing_design_mapping(native):
    root,ids,m=native; m['samples'][0]['design_id']=None
    with pytest.raises(ValueError,match='provenance'): design_split(m)
    ids.pop(next(iter(ids)))
    with pytest.raises(ValueError,match='cover'): build_manifest(root,'s',pixel_nm=20,design_ids=ids)

def test_duplicate_target_across_groups(native):
    root,ids,m=native; a,b=m['samples'][0],m['samples'][2]; p=root/a['files']['target']['path']; q=root/b['files']['target']['path']; q.write_bytes(p.read_bytes())
    with pytest.raises(ValueError,match='duplicate'): design_split(build_manifest(root,'s',pixel_nm=20,design_ids=ids))

@pytest.mark.parametrize('task,last',[('simulation','printed'),('soft_simulation','resist')])
def test_simulation_roles(tmp_path,task,last):
    for role in ('pixelILT','litho',last):
        (tmp_path/role).mkdir(); png(tmp_path/role/'a.png',np.full((5,6),128 if role!='printed' else 255))
    m=build_manifest(tmp_path,'s',task=task,pixel_nm=20); assert set(Dataset(tmp_path,m).load('a'))=={'pixelILT','litho',last}

@pytest.mark.parametrize('pitch',[0,-1,float('nan')])
def test_bad_pitch(native,pitch):
    with pytest.raises(ValueError): build_manifest(native[0],'s',pixel_nm=pitch)

def test_edge_perimeter_and_identity():
    a=np.zeros((10,10),bool); a[2:6,2:7]=1
    assert len(edge_midpoints(a))==18
    r=edge_placement(a,a,20); assert r['target_to_print']['mean_nm']==0 and r['print_to_target']['violations']==0

def test_edge_full_image():
    assert len(edge_midpoints(np.ones((3,4),bool)))==14

def test_edge_missing_and_empty():
    a=np.eye(5,dtype=bool); b=np.zeros_like(a); r=edge_placement(a,b,20)
    assert r['target_to_print']['mean_nm'] is None and r['target_to_print']['unmatched']==len(edge_midpoints(a))
    assert r['print_to_target']['samples']==0
    assert edge_placement(b,b,20)['target_to_print']['violations']==0

def test_edge_shift():
    a=np.zeros((10,10),bool); a[2:8,2:5]=1; b=np.roll(a,1,axis=1)
    r=edge_placement(a,b,20,15); assert r['target_to_print']['max_nm']==20 and r['target_to_print']['violations']>0
    assert edge_placement(a,b,20,20)['target_to_print']['violations']==0

def test_variation_envelope_not_pair():
    a=np.zeros((3,3),bool); b=a.copy(); b[0,0]=1; c=a.copy(); c[1,1]=1
    r=lithography_metrics(a,b,pixel_nm=2,corners=[a,b,c],extremes=[a,b]); assert r['l2_area_nm2']==4 and r['l2_mean_binary']==1/9
    assert r['pvb_envelope']['pvb_nm2']==8 and r['pvb_pair']['pvb_nm2']==4
    assert process_variation([b,b],2)['pvb_pixels']==0

@pytest.mark.parametrize('bad',[np.array([[.5]]),np.array([[np.nan]]),np.zeros((2,2,2)),np.zeros((0,2))])
def test_invalid_binary(bad):
    with pytest.raises(ValueError): binary(bad)

def test_metric_shape_and_corner_validation():
    with pytest.raises(ValueError): lithography_metrics(np.zeros((2,2)),np.zeros((2,3)),pixel_nm=1)
    with pytest.raises(ValueError): process_variation([np.zeros((2,2))],1)
    with pytest.raises(ValueError): process_variation([np.zeros((2,2)),np.zeros((3,2))],1)

def problem():
    a=np.zeros((16,16),bool); a[3:12,4:9]=1; return InverseProblem(a,MaskGrid(a.shape,2))

@pytest.mark.parametrize('method',['gd','adam','random','gp-ei'])
@pytest.mark.parametrize('budget',[7,8])
def test_equal_budget(method,budget):
    p=problem(); a,t=equal_budget(p,method,budget,seed=3); assert t['units']==budget==t['forward_calls']+t['gradient_calls']
    assert t['best_loss']==min(h['loss'] for h in t['history'])
    assert p.value_grad(a,gradient=False)[0]==pytest.approx(t['best_loss'])
    b,u=equal_budget(p,method,budget,seed=3); np.testing.assert_array_equal(a,b); assert t['history']==u['history']

def test_oracle_exhaustion():
    p=problem(); o=BudgetOracle(p,4); a=p.grid.initial(p.target); o.call(a,True); o.call(a,True)
    with pytest.raises(RuntimeError,match='exceeded'): o.call(a)

def test_openilt_missing(tmp_path):
    with pytest.raises(FileNotFoundError): run_openilt(tmp_path,np.ones((64,64)),np.ones((64,64)),pixel_nm=1)

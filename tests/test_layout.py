import struct
import numpy as np
import pytest
from siliconzero.gds import parse_gds, read_gds, real8, GDSError
from siliconzero.geometry import Polygon, LayerKey, LayerSpec, Window, rasterize, layout_scenario
from siliconzero.layout_demo import library, cell, boundary, ref, fixture, rec, i2, text, xy, run
from siliconzero.contracts import Grid, Disturbance, ProcessConfig, ExposureAction, EtchAction
from siliconzero.core import ProcessEngine
from siliconzero.physics import Optics

K=LayerKey(1); S=LayerSpec('active','silicon'); M={K:S}
def box(x=0,y=0,w=20,h=20,key=K):return Polygon(key,[(x,y),(x+w,y),(x+w,y+h),(x,y+h)])
def leaf():return cell('A',boundary(1,0,[(0,0),(20,0),(20,10),(0,10)]))
def bounds(p):return np.array(p.shape.bounds)

@pytest.mark.parametrize('raw,value', [('4110000000000000',1),('c120000000000000',-2),('4080000000000000',.5),('0000000000000000',0),('4210000000000000',16)])
def test_real8_known_constants(raw,value):assert real8(bytes.fromhex(raw))==value

def test_hierarchy_and_datatypes():
    l=parse_gds(fixture()); assert l.top_cells==('TOP',); assert l.dbu_nm==1
    p=l.flatten(); assert len(p)==11; assert sum(x.layer==K for x in p)==6; assert sum(x.layer==LayerKey(2,7) for x in p)==5
    assert np.allclose(bounds(p[0]),(100,100,280,220)); assert np.allclose(bounds(p[8]),(1080,900,1200,1080))

def test_units():
    l=parse_gds(library(leaf(),dbu_m=2e-9)); assert l.dbu_nm==2; assert np.allclose(bounds(l.flatten()[0]),(0,0,40,20))

def test_nested_transform():
    l=parse_gds(library(leaf(),cell('B',ref('A',[(10,20)],angle=90,reflect=True,mag=2)),cell('C',ref('B',[(100,200)],angle=180))))
    assert np.allclose(bounds(l.flatten()[0]),(70,140,90,180))

def test_rotated_aref_vectors_not_rotated_twice():
    l=parse_gds(library(leaf(),cell('B',ref('A',[(100,100),(100,160),(60,100)],(2,2),angle=90))))
    assert np.allclose([bounds(p) for p in l.flatten()],[(90,100,100,120),(90,130,100,150),(70,100,80,120),(70,130,80,150)])

def test_negative_coords_and_translation():
    l=parse_gds(library(leaf(),cell('B',ref('A',[(-30,-50)])))); assert np.allclose(bounds(l.flatten()[0]),(-30,-50,-10,-40))

def test_multiple_top():
    l=parse_gds(library(leaf(),cell('B'))); assert l.top_cells==('A','B')
    with pytest.raises(GDSError):l.flatten()
    assert len(l.flatten('A'))==1

@pytest.mark.parametrize('data',[b'',fixture()[:-1],fixture()+rec(4),b'\x00\x00\x00\x00',library(leaf(),leaf()),library(cell('A',ref('missing',[(0,0)]))),library(cell('A',ref('A',[(0,0)]))),library(cell('A',ref('B',[(0,0)])),cell('B',ref('A',[(0,0)]))),library(cell('A',rec(9)+rec(17))),library(cell('A',rec(8)+i2(13,1)+i2(14,0)+xy([(0,0),(10,0),(10,10),(0,10)])+rec(17))),library(leaf(),cell('B',rec(10)+text(18,'A')+rec(26,1,b'\x00\x02')+xy([(0,0)])+rec(17))),library(leaf(),cell('B',ref('A',[(0,0),(0,0),(0,0)],(0,1))))])
def test_reject_bad_stream(data):
    with pytest.raises(GDSError):parse_gds(data)

def test_limits(tmp_path):
    p=tmp_path/'a.gds'; p.write_bytes(fixture())
    with pytest.raises(GDSError):read_gds(p,max_bytes=10)
    l=read_gds(p)
    with pytest.raises(GDSError):l.flatten(max_instances=3)
    with pytest.raises(GDSError):l.flatten(max_depth=1)

@pytest.mark.parametrize('v',[[(0,0),(1,1),(0,1),(1,0)],[(0,0),(1,0),(2,0)],[(0,0),(1,0),(0,float('nan'))],[(0,0),(0,0),(0,0)]])
def test_invalid_polygon(v):
    with pytest.raises(ValueError):Polygon(K,v)

def test_pixel_center_origin_y_convention():
    r=rasterize([box(-10,-20,10,10)],Window(Grid(2,3,10),(-10,-20)),M)['active']; assert np.array_equal(r.mask,[[1,0,0],[0,0,0]])

def test_center_boundary_inclusive():
    r=rasterize([box(5,5,10,10)],Window(Grid(2,2,10)),M)['active']; assert r.mask.sum()==4

def test_area_fraction_overlap_union_and_clip():
    w=Window(Grid(2,2,10)); r=rasterize([box(-5,0,10,10),box(0,0,10,10),box(10,0,5,10)],w,M,mode='area')['active']; assert np.allclose(r.coverage,[[1,.5],[0,0]]); assert r.vector_area_nm2==150; assert r.mask.sum()==2

def test_area_threshold():
    r=rasterize([box(0,0,2,10)],Window(Grid(1,1,10)),M,mode='area',threshold=.3)['active']; assert r.coverage[0,0]==.2; assert not r.mask.any()

def test_concave():
    p=Polygon(K,[(0,0),(20,0),(20,10),(10,10),(10,20),(0,20)])
    r=rasterize([p],Window(Grid(2,2,10)),M,mode='area')['active']; assert np.array_equal(r.coverage,[[1,1],[1,0]])

def test_empty_and_unmapped():
    w=Window(Grid(2,2,10)); p=box(key=LayerKey(1,1))
    with pytest.raises(ValueError):rasterize([p],w,M)
    r=rasterize([p],w,M,ignore_unmapped=True)['active']; assert not r.mask.any(); assert r.vector_area_nm2==0
    with pytest.raises(ValueError):layout_scenario(r,w,Disturbance(0,1),family=0)

def test_mapping_merge_and_conflict():
    k=LayerKey(1,1); w=Window(Grid(2,2,10)); p=[box(0,0,10,10),box(10,0,10,10,k)]
    assert rasterize(p,w,{K:S,k:S},mode='area')['active'].vector_area_nm2==200
    with pytest.raises(ValueError):rasterize(p,w,{K:S,k:LayerSpec('active','metal')})

def test_immutability():
    a=np.array([[0,0],[10,0],[10,10],[0,10]]); p=Polygon(K,a); a[:]=5; assert p.vertices_nm[0]==(0,0)
    r=rasterize([p],Window(Grid(1,1,10)),M)['active']
    with pytest.raises(ValueError):r.mask.setflags(write=True)
    with pytest.raises(ValueError):r.coverage.setflags(write=True)
    l=parse_gds(fixture())
    with pytest.raises(TypeError):l.cells['A']=()

def test_process_integration():
    w=Window(Grid(64,64,20)); r=rasterize(parse_gds(fixture()).flatten(),w,{K:S,LayerKey(2,7):LayerSpec('contact','metal')},mode='area')['active']; s=layout_scenario(r,w,Disturbance(0,1),family=0)
    e=ProcessEngine(ProcessConfig(w.grid,Optics(pixel_nm=20))); e.reset(s); e.step(ExposureAction(2)); tr=e.step(EtchAction(1)); assert tr.terminated and 0<=tr.reward<=1

def test_demo_reproducibility(tmp_path):
    p=tmp_path/'f.gds';p.write_bytes(fixture()); a=run(p);b=run(p);assert a==b
    for r in a['resolutions']:
        assert r['layers']['active']['vector_nm2']==143200
        assert r['layers']['contact']['vector_nm2']==30000
        for d in r['layers'].values(): assert d['integrated_area_nm2']==pytest.approx(d['vector_nm2'])

def test_window_mismatch_rejected():
    w=Window(Grid(2,2,10)); r=rasterize([box()],w,M)['active']
    with pytest.raises(ValueError):layout_scenario(r,Window(w.grid,(10,10)),Disturbance(0,1),family=0)

"""Generate a synthetic hierarchical GDS fixture and run F0 experiments."""
import argparse, hashlib, json, struct
from pathlib import Path
import numpy as np
from .gds import read_gds
from .geometry import LayerKey, LayerSpec, Window, rasterize, layout_scenario
from .contracts import Grid, ProcessConfig, Disturbance, ExposureAction, EtchAction
from .core import ProcessEngine
from .physics import Optics, metrics
from .verification import topology, process_window
from .provenance import manifest

# Minimal fixture writer, intentionally separate from reader. Not a general GDS exporter.
def rec(k,t=0,b=b''):
    if len(b)%2: b+=b'\0'
    return struct.pack('>HBB',len(b)+4,k,t)+b

def real(v):
    if v==0:return bytes(8)
    exp=64; sign=128 if v<0 else 0; v=abs(v)
    while v>=1: v/=16; exp+=1
    while v<1/16: v*=16; exp-=1
    return bytes([sign|exp])+int(v*2**56).to_bytes(7,'big')

def text(k,s):return rec(k,6,s.encode('ascii'))
def i2(k,*v):return rec(k,2,struct.pack('>'+'h'*len(v),*v))
def xy(points):return rec(16,3,struct.pack('>'+'i'*(2*len(points)),*(q for p in points for q in p)))
def boundary(layer,dt,points):return rec(8)+i2(13,layer)+i2(14,dt)+xy([*points,points[0]])+rec(17)
def cell(name,*els):return i2(5,*([0]*12))+text(6,name)+b''.join(els)+rec(7)
def ref(name,points,counts=None,angle=None,mag=None,reflect=False):
    b=rec(11 if counts else 10)+text(18,name)
    if angle is not None or mag is not None or reflect:
        b+=rec(26,1,struct.pack('>H',0x8000 if reflect else 0))
        if mag is not None:b+=rec(27,5,real(mag))
        if angle is not None:b+=rec(28,5,real(angle))
    if counts:b+=i2(19,*counts)
    return b+xy(points)+rec(17)
def library(*cells,dbu_m=1e-9):return i2(0,600)+i2(1,*([0]*12))+text(2,'SILICONZERO')+rec(3,5,real(dbu_m/1e-6)+real(dbu_m))+b''.join(cells)+rec(4)
def fixture():
    unit=cell('UNIT',boundary(1,0,[(0,0),(180,0),(180,120),(0,120)]),boundary(2,7,[(30,20),(130,20),(130,80),(30,80)]))
    pair=cell('PAIR',ref('UNIT',[(0,0),(520,0),(0,360)],(2,2)))
    top=cell('TOP',ref('PAIR',[(100,100)]),ref('UNIT',[(1080,900)],angle=90,reflect=True),boundary(1,0,[(640,220),(900,220),(900,300),(760,300),(760,420),(640,420)]))
    return library(unit,pair,top)

def run(path):
    layout=read_gds(path); polys=layout.flatten('TOP'); mapping={LayerKey(1):LayerSpec('active','silicon'),LayerKey(2,7):LayerSpec('contact','metal','contact')}
    report={'source_sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest(),'dbu_nm':layout.dbu_nm,'cells':list(layout.cells),'top':list(layout.top_cells),'flattened_polygons':len(polys),'window_nm':[0,0,1280,1280],'area_threshold':.5,'layer_mapping':{'1/0':'active: silicon','2/7':'contact: metal'},'caution':'Synthetic geometry, uncalibrated F0 optics; no electrical or fabrication validation.','resolutions':[]}
    for pixel in (40.,20.,10.):
        g=Grid(round(1280/pixel),round(1280/pixel),pixel); w=Window(g)
        c=rasterize(polys,w,mapping,mode='center'); a=rasterize(polys,w,mapping,mode='area')
        res={'pixel_nm':pixel,'layers':{k:{'vector_nm2':v.vector_area_nm2,'integrated_area_nm2':float(v.coverage.sum()*pixel**2),'center_area_nm2':float(c[k].mask.sum()*pixel**2),'thresholded_area_nm2':float(v.mask.sum()*pixel**2),'center_vs_area_iou':metrics(c[k].mask,v.mask)['iou']} for k,v in a.items()}}
        if pixel==20:
            e=ProcessEngine(ProcessConfig(g,Optics(pixel_nm=pixel)))
            s=layout_scenario(a['active'],w,Disturbance(0.,1.),family=0,seed=42)
            recipes=[]
            for d in range(5):
                for et in range(3):
                    e.reset(s); e.step(ExposureAction(d)); tr=e.step(EtchAction(et)); recipes.append({'dose_index':d,'etch_index':et,**metrics(s.target,e.state.final),'topology':topology(s.target,e.state.final)})
            res['recipes']=recipes; res['best']=max(recipes,key=lambda r:r['iou'])
            best=res['best']; d,et=ExposureAction(best['dose_index']),EtchAction(best['etch_index'])
            e.reset(s); e.step(d); e.step(et); res['best_provenance']=manifest(e)
            res['process_window']=process_window(e,s,d,et,[-160,-80,0,80,160],[.8,.9,1.,1.1,1.2])
        report['resolutions'].append(res)
    return report

def main():
    p=argparse.ArgumentParser(); p.add_argument('--fixture',type=Path,default=Path('results/mvp02/hierarchy.gds')); p.add_argument('--output',type=Path,default=Path('results/mvp02/layout.json')); a=p.parse_args()
    a.fixture.parent.mkdir(parents=True,exist_ok=True); a.fixture.write_bytes(fixture()); result=run(a.fixture); a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result,indent=2))
if __name__=='__main__':main()

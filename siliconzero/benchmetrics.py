"""Explicit raster benchmark metrics; EPE is a local proxy, not OpenILT EPE."""
import numpy as np
from scipy.spatial import cKDTree
from .physics import metrics
from .verification import topology

def binary(x):
    a=np.asarray(x)
    if a.ndim!=2 or not a.size or a.dtype.kind not in 'buif' or not np.all((a==0)|(a==1)): raise ValueError('Expected binary 2-D image')
    return a.astype(bool)

def _pair(a,b):
    a,b=binary(a),binary(b)
    if a.shape!=b.shape: raise ValueError('Shape mismatch')
    return a,b

def _pitch(p):
    p=float(p)
    if not np.isfinite(p) or p<=0: raise ValueError('Invalid pixel pitch')
    return p

def edge_midpoints(mask):
    """Unit grid edge centers including image boundary, row/column coordinates."""
    a=binary(mask); h,w=a.shape; p=np.pad(a,1)
    y,x=np.nonzero(p[1:h+2,1:w+1]!=p[:h+1,1:w+1]); horizontal=np.column_stack((y,x+.5))
    y,x=np.nonzero(p[1:h+1,1:w+2]!=p[1:h+1,:w+1]); vertical=np.column_stack((y+.5,x))
    return np.concatenate((horizontal,vertical))

def edge_placement(target,printed,pixel_nm,tolerance_nm=15):
    """Symmetric nearest raster-edge-midpoint distances; no directional correspondence.
    Every unit edge is sampled; missing opposing contour is a violation with null distances.
    Not the upstream OpenILT sparse inward/outward probe count.
    """
    a,b=_pair(target,printed); pitch=_pitch(pixel_nm); tol=float(tolerance_nm)
    if not np.isfinite(tol) or tol<0: raise ValueError('Invalid EPE tolerance')
    ea,eb=edge_midpoints(a),edge_midpoints(b)
    def one(x,y):
        if not len(x): return dict(samples=0,violations=0,mean_nm=None,p95_nm=None,max_nm=None,unmatched=0)
        if not len(y): return dict(samples=len(x),violations=len(x),mean_nm=None,p95_nm=None,max_nm=None,unmatched=len(x))
        d=cKDTree(y).query(x)[0]*pitch
        return dict(samples=len(x),violations=int((d>tol).sum()),mean_nm=float(d.mean()),p95_nm=float(np.percentile(d,95)),max_nm=float(d.max()),unmatched=0)
    return dict(metric_id='raster-edge-midpoint-nearest-v1',tolerance_nm=tol,target_to_print=one(ea,eb),print_to_target=one(eb,ea))

def process_variation(corners,pixel_nm):
    pitch=_pitch(pixel_nm); a=[binary(x) for x in corners]
    if len(a)<2 or any(x.shape!=a[0].shape for x in a): raise ValueError('Need at least two aligned corners')
    envelope=np.logical_or.reduce(a)^np.logical_and.reduce(a)
    n=int(envelope.sum())
    return dict(corners=len(a),pvb_pixels=n,pvb_nm2=n*pitch**2,pvb_fraction=n/envelope.size)

def lithography_metrics(target,nominal,*,pixel_nm,corners=None,extremes=None,tolerance_nm=15):
    a,b=_pair(target,nominal); pitch=_pitch(pixel_nm); g=metrics(a,b); n=g['mismatch_pixels']
    r=dict(**g,l2_sum_binary=n,l2_mean_binary=n/a.size,l2_area_nm2=n*pitch**2,topology=topology(a,b),epe=edge_placement(a,b,pitch,tolerance_nm))
    if corners is not None:
        c=[_pair(a,x)[1] for x in corners]; r['pvb_envelope']=process_variation(c,pitch)
    if extremes is not None:
        if len(extremes)!=2: raise ValueError('Exactly two named extremes required')
        hi,lo=(_pair(a,x)[1] for x in extremes); r['pvb_pair']=process_variation([hi,lo],pitch)
    return r

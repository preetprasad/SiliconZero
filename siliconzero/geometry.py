"""Physical layout contracts. Cartesian nm; array row 0 is the lowest y."""
from dataclasses import dataclass
from types import MappingProxyType
import numpy as np
import shapely
from shapely.geometry import Polygon as SPolygon
from .contracts import Grid, Scenario, Disturbance, integer, finite, frozen_array

@dataclass(frozen=True, order=True)
class LayerKey:
    layer: int
    datatype: int = 0
    def __post_init__(self):
        for name in ('layer','datatype'):
            object.__setattr__(self,name,integer(getattr(self,name),name,0,65535))

@dataclass(frozen=True)
class LayerSpec:
    name: str
    material: str
    purpose: str = 'pattern'
    def __post_init__(self):
        if any(not isinstance(v,str) or not v.strip() for v in (self.name,self.material,self.purpose)):
            raise ValueError('Layer metadata must be nonempty strings')

@dataclass(frozen=True, eq=False)
class Polygon:
    layer: LayerKey
    vertices_nm: tuple
    def __post_init__(self):
        if not isinstance(self.layer,LayerKey): raise TypeError('Expected LayerKey')
        v=np.asarray(self.vertices_nm,dtype=float)
        if v.ndim!=2 or v.shape[1]!=2 or len(v)<3 or not np.isfinite(v).all(): raise ValueError('Invalid polygon coordinates')
        if np.array_equal(v[0],v[-1]): v=v[:-1]
        if len(v)<3: raise ValueError('Polygon needs three vertices')
        p=SPolygon(v)
        if not p.is_valid or p.is_empty or p.area<=0 or not np.isfinite(p.area): raise ValueError('Invalid or degenerate simple polygon')
        object.__setattr__(self,'vertices_nm',tuple(map(tuple,v.tolist())))
    @property
    def shape(self): return SPolygon(self.vertices_nm)

@dataclass(frozen=True)
class Window:
    grid: Grid
    origin_nm: tuple = (0.,0.)
    def __post_init__(self):
        if not isinstance(self.grid,Grid): raise TypeError('Expected Grid')
        x,y=self.origin_nm
        object.__setattr__(self,'origin_nm',(finite(x,'x'),finite(y,'y')))
        if self.grid.rows*self.grid.cols>1_000_000: raise ValueError('Raster pixel limit exceeded')
        if not np.isfinite(self.bounds).all(): raise ValueError('Invalid window bounds')
    @property
    def bounds(self):
        x,y=self.origin_nm; g=self.grid
        return (x,y,x+g.cols*g.pixel_nm,y+g.rows*g.pixel_nm)

@dataclass(frozen=True,eq=False)
class RasterLayer:
    spec: LayerSpec
    window: Window
    coverage: np.ndarray
    mask: np.ndarray
    vector_area_nm2: float
    def __post_init__(self):
        if not isinstance(self.spec,LayerSpec) or not isinstance(self.window,Window): raise TypeError('Invalid layer spec or window')
        a=frozen_array(self.coverage); b=frozen_array(self.mask,binary=True)
        if a.shape!=b.shape or a.shape!=self.window.grid.shape or np.any(a>1): raise ValueError('Invalid coverage')
        object.__setattr__(self,'coverage',a); object.__setattr__(self,'mask',b)
        area=finite(self.vector_area_nm2,'area')
        if area<0: raise ValueError('Negative area')
        object.__setattr__(self,'vector_area_nm2',area)

def rasterize(polygons, window, mapping, *, mode='center', threshold=.5, ignore_unmapped=False):
    """Union per named layer, clip to window, sample centers or exact pixel area.
    Distinct GDS keys can intentionally merge only when their specs match.
    """
    if mode not in ('center','area'): raise ValueError('Unknown raster mode')
    threshold=finite(threshold,'threshold',True)
    if threshold>1: raise ValueError('Threshold >1')
    if not isinstance(window,Window): raise TypeError('Expected Window')
    specs={}; groups={}
    for key,spec in mapping.items():
        if not isinstance(key,LayerKey) or not isinstance(spec,LayerSpec): raise TypeError('Invalid layer mapping')
        if spec.name in specs and specs[spec.name]!=spec: raise ValueError('Conflicting layer metadata')
        specs[spec.name]=spec; groups.setdefault(spec.name,[])
    for poly in polygons:
        if poly.layer not in mapping:
            if ignore_unmapped: continue
            raise ValueError(f'Unmapped layer: {poly.layer}')
        groups[mapping[poly.layer].name].append(poly.shape)
    g=window.grid; x,y,_,_=window.bounds; p=g.pixel_nm
    if len(groups)*g.rows*g.cols>4_000_000: raise ValueError('Total raster pixel limit exceeded')
    xx,yy=np.meshgrid(x+np.arange(g.cols)*p,y+np.arange(g.rows)*p)
    clip=shapely.box(*window.bounds); out={}
    for name,shapes in groups.items():
        union=shapely.intersection(shapely.union_all(shapes),clip)
        if mode=='center': coverage=shapely.covers(union,shapely.points(xx+p/2,yy+p/2)).astype(float)
        else:
            coverage=np.clip(shapely.area(shapely.intersection(union,shapely.box(xx,yy,xx+p,yy+p)))/(p*p),0,1)
        out[name]=RasterLayer(specs[name],window,coverage,coverage>=threshold,float(union.area))
    return MappingProxyType(out)

def layout_scenario(layer: RasterLayer, window: Window, disturbance: Disturbance, *, family: int, seed=None):
    """Bridge a selected nonempty binary layer into the legacy F0 process.
    Family is caller-assigned legacy category (0–2), not inferred from GDS.
    """
    if layer.window != window: raise ValueError('Raster/window mismatch')
    return Scenario(window.grid,family,layer.mask,disturbance,seed)

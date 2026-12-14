"""Strict bounded GDSII subset reader: BOUNDARY, SREF, AREF.
Unsupported geometry and absolute transform flags are errors, not omitted.
"""
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
import math, struct
import numpy as np
from .geometry import Polygon, LayerKey
from .contracts import integer

class GDSError(ValueError): pass

@dataclass(frozen=True)
class Reference:
    cell: str
    xy_nm: tuple
    columns: int=1
    rows: int=1
    angle: float=0.
    mag: float=1.
    reflect: bool=False

@dataclass(frozen=True)
class Layout:
    name: str
    dbu_nm: float
    user_unit_dbu: float
    cells: object
    @property
    def top_cells(self):
        refs={e.cell for elements in self.cells.values() for e in elements if isinstance(e,Reference)}
        return tuple(sorted(set(self.cells)-refs))
    def flatten(self, top=None, *, max_instances=100_000, max_depth=64):
        max_instances=integer(max_instances,'max_instances',1); max_depth=integer(max_depth,'max_depth',1,128)
        if top is None:
            if len(self.top_cells)!=1: raise GDSError('Explicit top required unless exactly one root exists')
            top=self.top_cells[0]
        out=[]; visits=0
        def visit(name,A,b,stack):
            nonlocal visits
            if name in stack: raise GDSError('Cyclic reference: '+ ' -> '.join((*stack,name)))
            if len(stack)>=max_depth: raise GDSError('Hierarchy depth limit exceeded')
            if name not in self.cells: raise GDSError(f'Unknown cell {name}')
            visits+=1
            if visits>max_instances: raise GDSError('Expansion limit exceeded')
            for e in self.cells[name]:
                if isinstance(e,Polygon):
                    visits+=1
                    if visits>max_instances: raise GDSError('Expansion limit exceeded')
                    out.append(Polygon(e.layer, np.asarray(e.vertices_nm)@A.T+b))
                else:
                    ang=math.radians(e.angle%360); c,s=math.cos(ang),math.sin(ang)
                    c=round(c,15); s=round(s,15)
                    local=e.mag*np.array([[c,-s],[s,c]])@np.diag([1,-1 if e.reflect else 1])
                    xy=np.asarray(e.xy_nm); origin=xy[0]
                    dx=(xy[1]-origin)/e.columns if len(xy)==3 else np.zeros(2)
                    dy=(xy[2]-origin)/e.rows if len(xy)==3 else np.zeros(2)
                    if e.columns*e.rows>max_instances-visits: raise GDSError('Expansion limit exceeded')
                    for j in range(e.rows):
                        for i in range(e.columns): visit(e.cell,A@local,A@(origin+i*dx+j*dy)+b,(*stack,name))
        visit(top,np.eye(2),np.zeros(2),())
        return tuple(out)

def real8(data):
    if len(data)!=8: raise GDSError('Invalid REAL8 length')
    if not any(data): return 0.
    mant=int.from_bytes(data[1:],'big')
    if mant==0: raise GDSError('Invalid REAL8 mantissa')
    return (-1 if data[0]&128 else 1)*math.ldexp(mant,4*((data[0]&127)-64)-56)

def records(data):
    pos=0
    while pos<len(data):
        if len(data)-pos<4: raise GDSError('Truncated record header')
        n,k,t=struct.unpack_from('>HBB',data,pos)
        if n<4 or n%2 or pos+n>len(data): raise GDSError('Invalid record length')
        yield k,t,data[pos+4:pos+n]
        pos+=n

def _name(b):
    try: s=b.rstrip(b'\0').decode('ascii')
    except UnicodeError as e: raise GDSError('Non-ASCII name') from e
    if not s or '\0' in s: raise GDSError('Invalid name')
    return s

def read_gds(path, *, max_bytes=32_000_000):
    max_bytes=integer(max_bytes,'max_bytes',1)
    with Path(path).open('rb') as f: data=f.read(max_bytes+1)
    if len(data)>max_bytes: raise GDSError('File size limit exceeded')
    return parse_gds(data)

def parse_gds(data):
    # Strict grammar for core records; metadata/property records intentionally unsupported.
    stream=iter(records(data))
    def take(k,t,n=None):
        try: a,b,v=next(stream)
        except StopIteration as e: raise GDSError('Unexpected EOF') from e
        if (a,b)!=(k,t) or (n is not None and len(v)!=n): raise GDSError(f'Expected record {k:02x}/{t}, got {a:02x}/{b}')
        return v
    take(0,2,2); take(1,2,24); name=_name(take(2,6)); units=take(3,5,16)
    user,dbu=real8(units[:8]),real8(units[8:])*1e9
    if not (0<user and 0<dbu and math.isfinite(dbu)): raise GDSError('Invalid units')
    cells={}; cell=None; element=None; fields={}; ended=False
    # Record type, payload byte count (None for variable)
    types={0x0d:(2,2),0x0e:(2,2),0x10:(3,None),0x12:(6,None),0x13:(2,4),0x1a:(1,2),0x1b:(5,8),0x1c:(5,8)}
    for k,t,v in stream:
        if ended: raise GDSError('Trailing records after ENDLIB')
        if element is not None:
            if k==0x11 and t==0 and not v:
                required={0x0d,0x0e,0x10} if element==8 else {0x12,0x10}|({0x13} if element==11 else set())
                allowed=required if element==8 else required|{0x1a,0x1b,0x1c}
                if not required<=fields.keys() or not fields.keys()<=allowed: raise GDSError('Missing or unexpected element fields')
                raw=fields[0x10]
                if len(raw)%8 or not raw: raise GDSError('Invalid XY')
                xy=np.frombuffer(raw,dtype='>i4').astype(float).reshape(-1,2)*dbu
                if element==8:
                    if len(xy)<4 or not np.array_equal(xy[0],xy[-1]): raise GDSError('BOUNDARY must be closed')
                    try: obj=Polygon(LayerKey(int.from_bytes(fields[13],'big'),int.from_bytes(fields[14],'big')),xy)
                    except ValueError as e: raise GDSError(str(e)) from e
                else:
                    if len(xy)!=(3 if element==11 else 1): raise GDSError('Wrong reference XY count')
                    cols,rows=struct.unpack('>hh',fields[0x13]) if element==11 else (1,1)
                    flags=int.from_bytes(fields.get(0x1a,b'\0\0'),'big')
                    if flags&0x7fff: raise GDSError('Unsupported absolute or reserved STRANS flags')
                    if (0x1b in fields or 0x1c in fields) and 0x1a not in fields: raise GDSError('Transform requires STRANS')
                    mag=real8(fields[0x1b]) if 0x1b in fields else 1.
                    angle=real8(fields[0x1c]) if 0x1c in fields else 0.
                    if min(cols,rows)<=0 or mag<=0: raise GDSError('Invalid array dimensions or magnification')
                    obj=Reference(_name(fields[0x12]),tuple(map(tuple,xy.tolist())),cols,rows,angle,mag,bool(flags&0x8000))
                cells[cell].append(obj); element=None; continue
            if k not in types or k in fields or t!=types[k][0] or (types[k][1] is not None and len(v)!=types[k][1]): raise GDSError(f'Unsupported or malformed element record {k:02x}')
            fields[k]=v; continue
        if k==5 and t==2 and len(v)==24 and cell is None:
            cell=_name(take(6,6))
            if cell in cells: raise GDSError('Duplicate cell')
            cells[cell]=[]
        elif k in (8,10,11) and t==0 and not v and cell is not None: element=k; fields={}
        elif k==7 and t==0 and not v and cell is not None: cell=None
        elif k==4 and t==0 and not v and cell is None: ended=True
        else: raise GDSError(f'Unsupported or misplaced record {k:02x}')
    if not ended or not cells: raise GDSError('Incomplete or empty library')
    # Validate references and cycles in all cells, including disconnected components.
    active=set(); done=set()
    def check(n,depth=0):
        if depth>=128: raise GDSError('Hierarchy depth limit exceeded')
        if n in active: raise GDSError('Cyclic reference')
        if n in done: return
        if n not in cells: raise GDSError(f'Unknown cell {n}')
        active.add(n)
        for e in cells[n]:
            if isinstance(e,Reference): check(e.cell,depth+1)
        active.remove(n); done.add(n)
    for n in cells: check(n)
    return Layout(name,dbu,user,MappingProxyType({n:tuple(e) for n,e in cells.items()}))

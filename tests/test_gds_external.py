"""Optional independent interoperability oracle using gdstk's writer and flattener."""
import pytest
import numpy as np
gdstk=pytest.importorskip('gdstk')
from siliconzero.gds import read_gds

def test_gdstk_roundtrip(tmp_path):
    lib=gdstk.Library(unit=1e-6,precision=1e-9)
    a=lib.new_cell('A'); a.add(gdstk.rectangle((0,0),(.1,.2),layer=3,datatype=7))
    b=lib.new_cell('B'); b.add(gdstk.Reference(a,origin=(.4,.6),rotation=np.pi/2,x_reflection=True,magnification=2))
    c=lib.new_cell('C'); c.add(gdstk.Reference(b,origin=(.1,.2),columns=2,rows=3,spacing=(1,2)))
    path=tmp_path/'oracle.gds';lib.write_gds(path)
    expected=sorted(tuple(np.round(np.asarray(p.bounding_box()).ravel()*1000,7)) for p in c.get_polygons())
    actual=sorted(tuple(np.round(p.shape.bounds,7)) for p in read_gds(path).flatten('C'))
    assert expected==actual

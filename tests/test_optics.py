import numpy as np
import pytest
from siliconzero.optics import (SourcePoint, Illumination, Pupil, ImagingConfig, abbe, compile_socs, hopkins_direct, transfer_stack, PartialCoherenceBackend)
from siliconzero.physics import Optics, aerial
from siliconzero.core import ProcessEngine, synthetic_scenario
from siliconzero.contracts import ExposureAction, EtchAction
from siliconzero.provenance import manifest

@pytest.mark.parametrize('focus',[-160,0,123])
def test_coherent_legacy(focus):
    m=np.random.default_rng(4).random((32,48))
    np.testing.assert_allclose(abbe(m,focus),aerial(m,focus),atol=2e-15)

@pytest.mark.parametrize('source',[Illumination(),Illumination.annular(.2,.8,2,8),Illumination.poles(.8,2),Illumination.poles(.7,4,45)])
def test_clear_dark_and_weight(source):
    s=ImagingConfig(source)
    np.testing.assert_allclose(abbe(np.ones((16,24)),settings=s),1,atol=1e-14)
    assert not abbe(np.zeros((16,24)),settings=s).any()
    assert np.isclose(source.weights.sum(),1)

@pytest.mark.parametrize('focus',[-80,0,100])
@pytest.mark.parametrize('boundary',['periodic','zero'])
def test_abbe_socs_direct(focus,boundary):
    s=ImagingConfig(Illumination.annular(.2,.9,2,5),Pupil(.1,.15,.08,.04,.03),boundary,2 if boundary=='zero' else 0)
    m=np.random.default_rng(8).random((8,9))*np.exp(1j*np.random.default_rng(9).random((8,9)))
    a=abbe(m,focus,settings=s)
    np.testing.assert_allclose(compile_socs(m.shape,focus,settings=s).image(m),a,atol=2e-14)
    np.testing.assert_allclose(hopkins_direct(m,focus,settings=s),a,atol=2e-14)

@pytest.mark.parametrize('source',[Illumination.poles(.8,2),Illumination.annular(0,.8,2,8)])
def test_socs_truncation(source):
    m=np.random.default_rng(0).random((32,32)); s=ImagingConfig(source)
    exact=abbe(m,settings=s); last=np.zeros_like(m); fraction=0
    for k in (1,2,len(source.points)):
        c=compile_socs(m.shape,settings=s,rank=k); im=c.image(m)
        assert np.all(im>=last-1e-13) and np.all(im<=exact+1e-13)
        assert c.retained_fraction>=fraction-1e-13
        last=im; fraction=c.retained_fraction
    np.testing.assert_allclose(last,exact,atol=1e-13)

def test_socs_reuse_and_immutable():
    s=ImagingConfig(Illumination.poles())
    c=compile_socs((16,20),settings=s)
    for seed in (0,1):
        m=np.random.default_rng(seed).random((16,20)); np.testing.assert_allclose(c.image(m),abbe(m,settings=s),atol=1e-14)
    with pytest.raises(ValueError): c.kernels.setflags(write=True)
    with pytest.raises(ValueError): c.image(np.ones((15,20)))

def test_explicit_weighted_source():
    m=np.random.default_rng(0).random((32,32)); p=SourcePoint(.2,.3,2); q=SourcePoint(-.7,.1,6)
    mixed=abbe(m,settings=ImagingConfig(Illumination((p,q))))
    np.testing.assert_allclose(mixed,.25*abbe(m,settings=ImagingConfig(Illumination((p,))))+.75*abbe(m,settings=ImagingConfig(Illumination((q,)))),atol=1e-14)

def test_analytic_grating():
    # Spatial frequency 1/400 cycles/nm, passed by the ideal centered pupil.
    x=np.arange(40)*20; m=np.tile(.5+.25*np.cos(2*np.pi*x/400),(24,1))
    np.testing.assert_allclose(abbe(m),m*m,atol=1e-14)
    # 1/160 is blocked for coherent imaging.
    m=np.tile(.5+.25*np.cos(2*np.pi*x/160),(24,1))
    np.testing.assert_allclose(abbe(m),.25,atol=1e-14)

def test_off_axis_grating():
    # Positive first order admitted, negative order blocked under s=-0.7.
    x=np.arange(40)*20; m=np.tile(.5+.25*np.cos(2*np.pi*x/160),(24,1))
    expected=np.abs(.5+.125*np.exp(2j*np.pi*x/160))**2
    np.testing.assert_allclose(abbe(m,settings=ImagingConfig(Illumination((SourcePoint(-.7,0),)))),np.tile(expected,(24,1)),atol=1e-14)

def test_periodic_translation():
    m=np.random.default_rng(1).random((32,48)); s=ImagingConfig(Illumination.poles(),Pupil(coma=.1))
    np.testing.assert_allclose(abbe(np.roll(m,4,axis=1),settings=s),np.roll(abbe(m,settings=s),4,axis=1),atol=1e-14)

def test_zero_padding_reference():
    m=np.zeros((32,32)); m[8:24,:5]=1
    padded=np.pad(m,16); z=abbe(m,settings=ImagingConfig(boundary='zero',pad_pixels=16))
    np.testing.assert_allclose(z,abbe(padded)[16:-16,16:-16],atol=1e-14)
    assert z[10,-1]<abbe(m)[10,-1]

def test_pupil_support_and_aberrations():
    p=Pupil(inner_radius=.2,apodization=.4,astigmatism=.1,coma=.02,spherical=.03)
    x=np.array([0.,.5,1.1]); y=np.zeros(3)
    h=p.evaluate(x,y,0,Optics()); assert h[0]==0 and h[2]==0
    assert np.isclose(abs(h[1]),np.exp(-.4*.25)) and h[1].imag!=0

def test_provenance_backend_and_engine():
    s=synthetic_scenario(10); hashes=[]
    for source in (Illumination(),Illumination.poles()):
        e=ProcessEngine(backend=PartialCoherenceBackend(ImagingConfig(source)))
        e.reset(s); e.step(ExposureAction(2)); t=e.step(EtchAction(1)); assert t.terminated and 0<=t.reward<=1
        h=manifest(e); assert 'backend_config' in h['inputs']; hashes.append(h['input_sha256'])
    assert hashes[0]!=hashes[1]

def test_frequency_grid_convergence_bandlimited():
    values=[]
    for pixel in (40,20,10):
        x=np.arange(800//pixel)*pixel; m=np.tile(.5+.25*np.cos(2*np.pi*x/400),(800//pixel,1))
        values.append(abbe(m,optics=Optics(pixel_nm=pixel)))
    np.testing.assert_allclose(values[0],values[1][::2,::2],atol=1e-14)
    np.testing.assert_allclose(values[1],values[2][::2,::2],atol=1e-14)

@pytest.mark.parametrize('fn',[lambda:SourcePoint(2,0),lambda:SourcePoint(0,0,0),lambda:Illumination(()),lambda:Illumination.annular(.8,.2),lambda:Illumination.poles(count=3),lambda:Pupil(inner_radius=1),lambda:Pupil(coma=float('nan')),lambda:ImagingConfig(boundary='zero'),lambda:ImagingConfig(pad_pixels=1),lambda:abbe([[float('nan')]]),lambda:abbe([[1.1]]),lambda:compile_socs((8,8),rank=2),lambda:hopkins_direct(np.ones((17,17))),lambda:PartialCoherenceBackend(rank=1),lambda:transfer_stack((4096,4096))])
def test_validation(fn):
    with pytest.raises(ValueError): fn()

"""Scalar thin-mask partially coherent imaging, discrete source quadrature.

Frequency units cycles/nm; source coordinates (sx,sy) in pupil-radius units.
The shifted pupil convention is H(f+s). No per-image normalization.
"""
from dataclasses import dataclass, asdict
from numbers import Integral
import numpy as np
from .contracts import finite, integer
from . import physics

@dataclass(frozen=True)
class SourcePoint:
    sx: float
    sy: float
    weight: float = 1.
    def __post_init__(self):
        for k in ('sx','sy','weight'):
            object.__setattr__(self,k,finite(getattr(self,k),k,k=='weight'))
        if np.hypot(self.sx,self.sy)>1+1e-12: raise ValueError('Source outside unit pupil radius')

@dataclass(frozen=True)
class Illumination:
    points: tuple[SourcePoint,...] = (SourcePoint(0,0),)
    def __post_init__(self):
        p=tuple(self.points)
        if not p or not all(isinstance(x,SourcePoint) for x in p): raise ValueError('Expected nonempty source points')
        if len(p)>1024: raise ValueError('Source point limit exceeded')
        if not np.isfinite(sum(x.weight for x in p)): raise ValueError('Nonfinite weight sum')
        object.__setattr__(self,'points',p)
    @classmethod
    def annular(cls, inner=0., outer=.7, radial=3, angular=12):
        """Equal-area midpoint radial quadrature with uniform angular samples."""
        inner,outer=finite(inner,'inner'),finite(outer,'outer')
        radial,angular=integer(radial,'radial',1),integer(angular,'angular',1)
        if not 0<=inner<outer<=1 or radial*angular>1024: raise ValueError('Invalid annular source')
        return cls(tuple(SourcePoint(float(r*np.cos(t)),float(r*np.sin(t)))
            for r in np.sqrt(inner**2+(np.arange(radial)+.5)/radial*(outer**2-inner**2))
            for t in 2*np.pi*(np.arange(angular)+.5)/angular))
    @classmethod
    def poles(cls, sigma=.7, count=2, angle_deg=0.):
        sigma=finite(sigma,'sigma',True); count=integer(count,'count',2,4); angle=finite(angle_deg,'angle_deg')
        if count not in (2,4) or sigma>1: raise ValueError('Expected dipole or quadrupole')
        return cls(tuple(SourcePoint(float(sigma*np.cos(t)),float(sigma*np.sin(t))) for t in np.deg2rad(angle)+2*np.pi*np.arange(count)/count))
    @property
    def weights(self):
        w=np.array([p.weight for p in self.points]); return w/w.sum()

@dataclass(frozen=True)
class Pupil:
    inner_radius: float=0.
    apodization: float=0.
    astigmatism: float=0.
    coma: float=0.
    spherical: float=0.
    def __post_init__(self):
        for k in asdict(self): object.__setattr__(self,k,finite(getattr(self,k),k))
        if not 0<=self.inner_radius<1 or self.apodization<0: raise ValueError('Invalid pupil')
    def evaluate(self,x,y,focus_nm,optics):
        """Unnormalised real Zernike-like polynomials in waves, x-oriented."""
        r2=x*x+y*y
        support=(r2<=1)&(r2>=self.inner_radius**2)
        wave=self.astigmatism*(x*x-y*y)+self.coma*(3*r2-2)*x+self.spherical*(6*r2*r2-6*r2+1)
        phase=2*np.pi*wave-np.pi*optics.wavelength_nm*focus_nm*r2*(optics.numerical_aperture/optics.wavelength_nm)**2
        return support*np.exp(-self.apodization*r2+1j*phase)

@dataclass(frozen=True)
class ImagingConfig:
    illumination: Illumination=Illumination()
    pupil: Pupil=Pupil()
    boundary: str='periodic'
    pad_pixels: int=0
    def __post_init__(self):
        if not isinstance(self.illumination,Illumination) or not isinstance(self.pupil,Pupil): raise TypeError('Invalid optical configuration')
        n=integer(self.pad_pixels,'pad_pixels',0,4096)
        if self.boundary not in ('periodic','zero') or (self.boundary=='periodic' and n!=0) or (self.boundary=='zero' and n==0): raise ValueError('Boundary requires periodic/no padding or zero/positive padding')
        object.__setattr__(self,'pad_pixels',n)

@dataclass(frozen=True,eq=False)
class SOCS:
    kernels: np.ndarray # weighted transfer functions; singular values absorbed
    eigenvalues: np.ndarray # full source-space spectrum
    retained_fraction: float
    original_shape: tuple[int,int]
    pad_pixels: int
    def image(self,mask):
        m=_mask(mask)
        if m.shape!=self.original_shape: raise ValueError('Mask shape differs from compiled SOCS')
        spectrum=np.fft.fft2(_pad(m,self.pad_pixels))
        out=np.zeros(spectrum.shape)
        for k in self.kernels: out+=np.abs(np.fft.ifft2(spectrum*k))**2
        return _crop(out,self.pad_pixels)

def _mask(mask):
    a=np.asarray(mask)
    if a.ndim!=2 or not a.size or a.dtype.kind not in 'buifc' or not np.isfinite(a).all() or np.any(np.abs(a)>1+1e-12): raise ValueError('Expected finite 2-D complex amplitude mask with magnitude <= 1')
    return a.astype(complex)
def _pad(m,n): return np.pad(m,n) if n else m
def _crop(a,n): return a[n:-n,n:-n].copy() if n else a

def _grid(shape,optics,settings,focus_nm):
    if len(shape)!=2: raise ValueError('Expected 2-D shape')
    rows,cols=(integer(n,'shape',1) for n in shape)
    if not isinstance(optics,physics.Optics) or not isinstance(settings,ImagingConfig): raise TypeError('Invalid optical configuration')
    finite(focus_nm,'focus_nm')
    cut=optics.numerical_aperture/optics.wavelength_nm
    # Intensity bandwidth <=2*cut; shifted mask bandwidth <=2*cut for sigma<=1.
    if 1/(2*optics.pixel_nm)<2*cut: raise ValueError('Undersampled optical grid')
    n=settings.pad_pixels; rows+=2*n; cols+=2*n
    if rows*cols*len(settings.illumination.points)>8_000_000: raise ValueError('Source-grid memory budget exceeded')
    x=np.fft.fftfreq(cols,optics.pixel_nm)[None,:]/cut
    y=np.fft.fftfreq(rows,optics.pixel_nm)[:,None]/cut
    return x,y

def transfer_stack(shape,optics=physics.Optics(),settings=ImagingConfig(),focus_nm=0.):
    """A[s,f]=sqrt(w_s) H(f+s); TCC[f,g]=sum_s A[s,f] conj(A[s,g])."""
    x,y=_grid(shape,optics,settings,focus_nm)
    return np.stack([np.sqrt(w)*settings.pupil.evaluate(x+p.sx,y+p.sy,focus_nm,optics) for p,w in zip(settings.illumination.points,settings.illumination.weights)])

def abbe(mask,focus_nm=0.,optics=physics.Optics(),settings=ImagingConfig()):
    m=_mask(mask); a=transfer_stack(m.shape,optics,settings,focus_nm)
    spectrum=np.fft.fft2(_pad(m,settings.pad_pixels)); out=np.zeros(spectrum.shape)
    for h in a: out+=np.abs(np.fft.ifft2(spectrum*h))**2
    return _crop(out,settings.pad_pixels)

def compile_socs(shape,focus_nm=0.,optics=physics.Optics(),settings=ImagingConfig(),rank=None):
    """Factor the Hopkins TCC through the small source-space Gram matrix.

    Unitary rotation of the rows of A preserves sum-of-squared fields.
    No dense frequency-by-frequency TCC is constructed. Trace fraction is
    not an image-relative error guarantee. No renormalization after truncation.
    """
    a=transfer_stack(shape,optics,settings,focus_nm); flat=a.reshape(len(a),-1)
    gram=flat@flat.conj().T
    vals,u=np.linalg.eigh(gram); vals=np.maximum(vals[::-1],0); u=u[:,::-1]
    k=len(vals) if rank is None else integer(rank,'rank',1,len(vals))
    kernels=(u[:,:k].conj().T@flat).reshape(k,*a.shape[1:])
    total=vals.sum(); fraction=float(vals[:k].sum()/total) if total else 1.
    # immutable arrays for reusable model
    kernels=np.frombuffer(kernels.tobytes(),dtype=kernels.dtype).reshape(kernels.shape)
    vals=np.frombuffer(vals.tobytes(),dtype=vals.dtype)
    return SOCS(kernels,vals,fraction,tuple(shape),settings.pad_pixels)

def hopkins_direct(mask,focus_nm=0.,optics=physics.Optics(),settings=ImagingConfig()):
    """Tiny-grid explicit TCC quadratic-form oracle, not a production solver."""
    m=_mask(mask); padded=_pad(m,settings.pad_pixels); n=padded.size
    if n>256: raise ValueError('Explicit TCC oracle limited to 256 pixels')
    a=transfer_stack(m.shape,optics,settings,focus_nm).reshape(len(settings.illumination.points),n)
    tcc=a.T@a.conj(); spectrum=np.fft.fft2(padded).ravel()
    y,x=np.indices(padded.shape); fy,fx=np.meshgrid(np.fft.fftfreq(padded.shape[0]),np.fft.fftfreq(padded.shape[1]),indexing='ij')
    basis=np.exp(2j*np.pi*(y.ravel()[:,None]*fy.ravel()+x.ravel()[:,None]*fx.ravel()))*spectrum/n
    out=np.einsum('ij,jk,ik->i',basis,tcc,basis.conj(),optimize=True).real.reshape(padded.shape)
    return _crop(np.maximum(out,0),settings.pad_pixels)

@dataclass(frozen=True)
class PartialCoherenceBackend:
    settings: ImagingConfig=ImagingConfig()
    method: str='abbe'
    rank: int|None=None
    def __post_init__(self):
        if not isinstance(self.settings,ImagingConfig) or self.method not in ('abbe','socs') or (self.method=='abbe' and self.rank is not None): raise ValueError('Invalid backend')
        if self.rank is not None: integer(self.rank,'rank',1,len(self.settings.illumination.points))
    @property
    def model_id(self): return 'f1-scalar-partial-'+self.method+'-v1'
    def image(self,scenario,config):
        f=scenario.disturbance.focus_nm
        if self.method=='abbe': return abbe(scenario.target,f,config.optics,self.settings)
        return compile_socs(scenario.target.shape,f,config.optics,self.settings,self.rank).image(scenario.target)
    def develop(self,intensity,dose,config): return physics.develop(intensity,dose,config.optics)
    def etch(self,opening,bias_px,config): return physics.etch_proxy(opening,bias_px)
    def provenance(self): return dict(settings=asdict(self.settings),method=self.method,rank=self.rank)

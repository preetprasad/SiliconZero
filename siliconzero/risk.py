"""Statistical evaluation conditional on a declared simulated distribution."""
import numpy as np
from scipy.stats import norm
from .contracts import integer, finite

def wilson(successes,n,confidence=.95):
    n=integer(n,'n',1); k=integer(successes,'successes',0,n); c=finite(confidence,'confidence')
    if not 0<c<1: raise ValueError('Confidence outside (0,1)')
    p=k/n; z=norm.ppf((1+c)/2); denom=1+z*z/n
    center=(p+z*z/(2*n))/denom; half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/denom
    return (0. if k==0 else float(max(0,center-half)),1. if k==n else float(min(1,center+half)))

def lower_cvar(values,alpha=.1):
    x=np.asarray(values,dtype=float); a=finite(alpha,'alpha')
    if x.ndim!=1 or not x.size or not np.isfinite(x).all() or not 0<a<=1: raise ValueError('Invalid values/tail fraction')
    x=np.sort(x); mass=a*len(x); k=min(len(x),int(np.floor(mass)))
    return float((x[:k].sum()+((mass-k)*x[k] if k<len(x) else 0))/mass)

def summarize(ious,passes,alpha=.1,confidence=.95):
    x=np.asarray(ious,dtype=float); p=np.asarray(passes)
    if x.ndim!=1 or not x.size or x.shape!=p.shape or p.dtype.kind!='b' or not np.isfinite(x).all() or np.any((x<0)|(x>1)): raise ValueError('Invalid trial arrays')
    k=int(p.sum()); n=len(x)
    return dict(trials=n,accepted=k,acceptance=k/n,wilson_interval=wilson(k,n,confidence),confidence=confidence,
                mean_iou=float(x.mean()),std_iou=float(x.std(ddof=1)) if n>1 else None,
                worst_iou=float(x.min()),p05_iou=float(np.quantile(x,.05)),lower_cvar_iou=lower_cvar(x,alpha),tail_fraction=alpha)

def paired_stratified_bootstrap(differences,seed=0,resamples=2000,confidence=.95):
    """Resample independent trial pairs within fixed layouts, equal layout weights.
    Does not estimate uncertainty across new layouts or physical model error.
    """
    x=np.asarray(differences,dtype=float); n=integer(resamples,'resamples',1,100000); c=finite(confidence,'confidence')
    if x.ndim!=2 or min(x.shape)<2 or not np.isfinite(x).all() or not 0<c<1: raise ValueError('Invalid paired strata')
    if n*x.shape[1]>10_000_000: raise ValueError('Bootstrap resource limit')
    rng=np.random.default_rng(integer(seed,'seed',0)); out=np.zeros(n)
    for row in x: out+=row[rng.integers(0,len(row),size=(n,len(row)))].mean(axis=1)/len(x)
    return dict(mean=float(x.mean()),interval=[float(v) for v in np.quantile(out,[(1-c)/2,(1+c)/2])],confidence=c,resamples=n,seed=seed)

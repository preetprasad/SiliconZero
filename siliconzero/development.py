"""Opt-in column dissolution and exact discrete forward parameter sensitivities.
No depth-dependent exposure, lateral developer transport or calibrated rates.
"""
from dataclasses import dataclass, replace
import numpy as np
from scipy.special import expit
from scipy.optimize import least_squares
from .contracts import finite
from .reaction import Kinetics, neutralize, REFERENCE_THRESHOLD
from .chemical_adjoint import ChemicalSolver, Ramp, neutral_adjoint, PARAMETERS, RampTrial
from .stochastic import overlay_image, shot_exposure, stream
from .optics import abbe

SENSITIVITIES=(*PARAMETERS,'start_k','end_k','seconds','exposure_scale')
ACTIVATION=np.array([.45,.40,.30,.35,.55])/8.617333262e-5

@dataclass(frozen=True)
class Development:
    thickness_nm: float=100.
    dark_rate: float=.02
    clear_rate: float=4.
    contrast: float=4.
    midpoint: float=.55
    seconds: float=60.
    def __post_init__(self):
        for name in ('thickness_nm','dark_rate','clear_rate','contrast','midpoint','seconds'):
            v=finite(getattr(self,name),name)
            if v<0: raise ValueError(name)
            object.__setattr__(self,name,v)
        if not (0<self.thickness_nm<=10000 and self.dark_rate<self.clear_rate<=1000 and 1<=self.contrast<=16 and 0<self.midpoint<1 and 0<self.seconds<=600): raise ValueError('development bounds')
    def rate(self,m,derivative=False):
        m=np.asarray(m,float)
        if not np.isfinite(m).all() or np.any((m<0)|(m>1)): raise ValueError('deprotection')
        # Normalised Hill saturation: exact dark and fully deprotected endpoints.
        n=self.contrast; a=self.midpoint**n; z=m**n
        f=(1+a)*z/(a+z)
        rate=self.dark_rate+(self.clear_rate-self.dark_rate)*f
        dr=(self.clear_rate-self.dark_rate)*(1+a)*a*n*m**(n-1)/(a+z)**2
        return (rate,dr) if derivative else rate
    def thickness(self,m,seconds=None):
        t=self.seconds if seconds is None else finite(seconds,'development time')
        if t<0: raise ValueError('development time')
        return np.maximum(0,self.thickness_nm-t*self.rate(m))
    def opening(self,m,field=1.):
        # Spatial dissolution resistance proxy, not variable film thickness.
        field=np.asarray(field,float)
        if not np.isfinite(field).all() or np.any(field<=0): raise ValueError('field')
        return self.seconds*self.rate(m)>=self.thickness_nm*field
    def soft(self,m,field=1.,slope=18.):
        r,dr=self.rate(m,True); field=np.asarray(field,float)
        if not np.isfinite(field).all() or np.any(field<=0): raise ValueError('field')
        p=expit(slope*(self.seconds*r/(self.thickness_nm*field)-1)); g=slope*p*(1-p)/(self.thickness_nm*field)
        return p,g*self.seconds*dr,g*r


def sensitivities(exposure,pitch,kin=Kinetics(),ramp=None,parameters=SENSITIVITIES):
    """Forward-mode derivatives of split solver w.r.t. raw rates, K, s, exposure multiplier.
    Clipping derivative uses >=0 convention, same as inherited adjoint.
    Returns deprotection and array of derivatives with leading parameter axis.
    """
    a=np.asarray(exposure,float).copy(); ramp=ramp or Ramp(kin.temperature_k,kin.temperature_k)
    if not parameters or len(set(parameters))!=len(parameters) or any(p not in SENSITIVITIES for p in parameters): raise ValueError('parameters')
    solver=ChemicalSolver(a.shape,pitch,kin,ramp); p=len(parameters); dt=solver.dt
    if not np.isfinite(a).all() or (a<0).any(): raise ValueError('exposure')
    q=np.full_like(a,kin.quencher_initial); A=np.zeros((p,*a.shape)); Q=np.zeros_like(A)
    if 'exposure_scale' in parameters: A[parameters.index('exposure_scale')]=a
    integ=np.zeros_like(a); I=np.zeros_like(A); eig=-4*(np.sin(np.pi*np.fft.fftfreq(a.shape[0]))[:,None]**2+np.sin(np.pi*np.fft.rfftfreq(a.shape[1]))[None,:]**2)/pitch**2
    def diff(x,h): return np.fft.irfft2(np.fft.rfft2(x,axes=(-2,-1))*h,s=a.shape,axes=(-2,-1))
    def broadcast(v): return v[:,None,None]
    for j,(ha,hq,k,l,kp) in enumerate(solver.ops):
        f=(j+.5)/kin.steps; T=ramp.at(f); rates=np.array(replace(kin,temperature_k=T).rates()); factors=np.exp(ACTIVATION*(1/373.15-1/T)); R=np.zeros((p,5)); ddt=np.zeros(p)
        for i,name in enumerate(parameters):
            if name in PARAMETERS:
                col=PARAMETERS.index(name); R[i,col]=factors[col]
            elif name in ('start_k','end_k'): R[i]=rates*ACTIVATION/T**2*((1-f) if name=='start_k' else f)
            elif name=='seconds': ddt[i]=1/kin.steps
        coeff=R*dt+ddt[:,None]*rates
        dha=broadcast(coeff[:,0])*eig*ha/2; dhq=broadcast(coeff[:,1])*eig*hq/2; dk=broadcast(coeff[:,2]); dl=broadcast(-coeff[:,3]*l/2)
        old=a; oldA=A
        aa=diff(a,ha); qq=diff(q,hq); AA=diff(A,ha)+diff(a,dha); QQ=diff(Q,hq)+diff(q,dhq)
        ar=np.maximum(aa,0)*l; qr=np.maximum(qq,0); AR=AA*(aa>=0)*l+np.maximum(aa,0)*dl; QR=QQ*(qq>=0)
        an,qn=neutralize(ar,qr,k); one=np.ones_like(ar); zero=np.zeros_like(ar)
        ja,jq=neutral_adjoint(ar,qr,k,one,zero); qa,qqj=neutral_adjoint(ar,qr,k,zero,one)
        AN=ja*AR+jq*QR-an*qn*dk; QN=qa*AR+qqj*QR-an*qn*dk
        af=diff(an*l,ha); qf=diff(qn,hq); A=(diff(AN*l+an*dl,ha)+diff(an*l,dha))*(af>=0); Q=(diff(QN,hq)+diff(qn,dhq))*(qf>=0)
        a=np.maximum(af,0); q=np.maximum(qf,0)
        integ+=kp*dt*(old+a)/2; I+=kp*dt*(oldA+A)/2+broadcast(coeff[:,4])*(old+a)/2
    return -np.expm1(-integ), I*np.exp(-integ)

class DevelopmentTrial(RampTrial):
    def __init__(self,*args,development=Development(),**kwargs):
        super().__init__(*args,**kwargs); self.development=development
    def expose(self,control):
        r=self.r; c=self.config; focus=r.disturbance.focus_nm+control.focus_nm
        if focus not in self._cache: self._cache[focus]=abbe(self.mask,focus,c.optics,self.settings)
        image=overlay_image(self._cache[focus],(r.overlay_xy_nm[0]+control.x_nm,r.overlay_xy_nm[1]+control.y_nm),self.pitch,r.noise.overlay_boundary)
        sampled=shot_exposure(image*control.dose*r.disturbance.dose_multiplier*r.dose_field,r.noise.photons_per_unit,stream(r.seed,'photons'))
        chem=ChemicalSolver(sampled.shape,self.pitch,self.kinetics,self.ramp).forward(sampled)[2]
        self.last_chem=chem; self.last_thickness=np.maximum(0,self.development.thickness_nm-self.development.seconds*self.development.rate(chem)/r.threshold_field)
        self.exposures+=1
        return image,self.development.opening(chem,r.threshold_field)


def calibrate_uncertainty(experiments,initial=Kinetics(steps=16)):
    """Known iid observation SD, local Gauss-Newton covariance in log-rate space.
    Rank-deficient fits return no covariance (not zero uncertainty). Bound hits flagged.
    """
    x0=np.log([getattr(initial,k) for k in PARAMETERS]); cache={}
    def evaluate(x):
        if 'x' in cache and np.array_equal(cache['x'],x): return cache['r'],cache['j']
        rate=np.exp(x); k=replace(initial,**dict(zip(PARAMETERS,rate))); rr=[]; jj=[]
        for e in experiments:
            a=np.asarray(e['exposure'],float); y=np.asarray(e['measured'],float); sd=finite(e['sigma'],'sigma',True)
            if y.shape!=a.shape or not np.isfinite(y).all(): raise ValueError('measurements')
            pred,J=sensitivities(a,e['pitch'],replace(k,seconds=e['seconds']),e['ramp'],PARAMETERS)
            rr.append(((pred-y)/sd).ravel()); jj.append((J.reshape(5,-1).T*rate)/sd)
        r=np.concatenate(rr); j=np.concatenate(jj); cache.update(x=x.copy(),r=r,j=j); return r,j
    if not experiments or not np.isfinite(x0).all(): raise ValueError('calibration')
    lo=x0-np.log(10); hi=np.minimum(x0+np.log(10),np.log(100.)); opt=least_squares(lambda x:evaluate(x)[0],x0,jac=lambda x:evaluate(x)[1],bounds=(lo,hi),max_nfev=70)
    _,s,v=np.linalg.svd(opt.jac,full_matrices=False); rank=int(np.sum(s>s[0]*1e-6)) if s.size and s[0]>0 else 0; cov=(v.T/(s*s))@v if rank==5 else None
    sd=np.sqrt(np.diag(cov)) if cov is not None else None
    return replace(initial,**dict(zip(PARAMETERS,np.exp(opt.x)))),dict(parameters=list(PARAMETERS),log_fit=opt.x.tolist(),rank=rank,singular_values=s.tolist(),covariance=None if cov is None else cov.tolist(),log_sd=None if sd is None else sd.tolist(),interval95=None if sd is None else np.exp(np.clip(opt.x[:,None]+sd[:,None]*np.array([-1.96,1.96]),-700,700)).tolist(),at_bound=bool(np.any(opt.active_mask)),success=bool(opt.success),nfev=opt.nfev,whitened_rmse=float(np.sqrt(np.mean(opt.fun**2))))

# Reuse the tested mask adjoint chain with a dissolution-based soft opening.
from .chemical_adjoint import ChemicalInverse
from .resist import balanced_loss
from .inverse import _unit
from scipy.special import logsumexp
class DevelopmentInverse(ChemicalInverse):
    def __init__(self,*args,development=Development(),**kwargs):
        super().__init__(*args,**kwargs); self.development=development
    def value_grad(self,params,*,gradient=True):
        self.calls+=1; self.gradient_calls+=int(gradient); m=self.grid.expand(_unit(params,self.grid.parameter_shape)); sp=np.fft.fft2(self._pad(m)); o=self.objective; pitch=self.config.grid.pixel_nm; losses=[]; grads=[]
        for r,k,s in zip(self.realizations,self.kernels,self.shifts):
            u=np.fft.ifft2(sp*k,axes=(-2,-1)); intensity=self._crop(np.sum(abs(u)**2,axis=0)); factor=self.control.dose*r.disturbance.dose_multiplier*r.dose_field; E=(s@intensity.ravel()).reshape(m.shape)*factor
            _,_,chem,tape=self.solver.forward(E,tape=gradient); prob,dm,_=self.development.soft(chem,r.threshold_field,o.slope); loss,dp=balanced_loss(prob,self.target,pitch,self.probes); losses.append(loss)
            if gradient:
                dE,_=self.solver.adjoint(tape,dp*dm); q=(s.T@(dE*factor).ravel()).reshape(m.shape); adj=np.fft.ifft2(np.fft.fft2(self._pad(q)*u,axes=(-2,-1))*k.conj(),axes=(-2,-1)); grads.append(2*self._crop(adj.real.sum(axis=0)))
        losses=np.asarray(losses); z=o.risk*(losses-losses.max()); w=np.exp(z-logsumexp(z)); cost=float(losses.max()+(logsumexp(z)-np.log(len(z)))/o.risk) if o.risk else float(losses.mean()); g=sum((v*x for v,x in zip(w,grads)),start=np.zeros_like(m))
        for axis in (0,1):
            delta=np.diff(m,axis=axis); norm=np.sqrt(delta**2+o.tv_epsilon**2); scale=o.tv*20/pitch; cost+=scale*float((norm-o.tv_epsilon).sum())/m.size
            if gradient:
                v=scale*delta/norm/m.size
                if axis==0: g[:-1]-=v; g[1:]+=v
                else: g[:,:-1]-=v; g[:,1:]+=v
        cost+=o.binary*float(np.mean(m*(1-m)))
        if gradient: g+=o.binary*(1-2*m)/m.size
        return cost,self.grid.reduce(g) if gradient else None

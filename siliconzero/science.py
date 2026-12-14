"""MVP09: synthetic fresh-design experiments and controlled policy diagnostics.
No external or physical wafer validation. All masks are generated per target.
"""
from dataclasses import dataclass
import hashlib
import numpy as np
from .robust import HistoryEnv, HistoryObservation, randomized
from .robust_demo import control_features


def digest(a):
    return hashlib.sha256(np.asarray(a,dtype=np.uint8).tobytes()).hexdigest()


def fresh_seed(part,run,index,layout=0):
    return int(np.random.SeedSequence([{'train':901,'validation':902,'test':903,'model':904}[part],run,index,layout]).generate_state(1,dtype=np.uint64)[0])


def generate_designs(groups=24,seed=90641):
    if not isinstance(groups,int) or groups<6 or groups>1000: raise ValueError('groups must be in [6,1000]')
    rng=np.random.default_rng(seed); arrays={}; rows=[]; seen=set()
    order=rng.permutation(groups); train=set(order[:groups//2]); val=set(order[groups//2:groups//2+groups//6])
    for g in range(groups):
        # Siblings share topology family, nominal width, orientation and motif sizes.
        gr=np.random.default_rng(np.random.SeedSequence([seed,g])); width=int(gr.integers(4,11)); rotation=int(gr.integers(4)); family=g%4
        specs=[(int(gr.integers(15,22)),int(gr.integers(15,22)),int(gr.integers(2,6))) for _ in range(4)]
        for t in range(2):
            a=np.zeros((64,64),bool)
            for j,(h,w,pad) in enumerate(specs):
                y=4+30*(j//2)+pad//2+t; x=4+30*(j%2)+pad//2+(t if j%2==0 else -t)
                k=min(width,h,w)
                if family==0: a[y:y+h,x:x+k]=1; a[y:y+k,x:x+w]=1
                elif family==1: a[y:y+h,x:x+k]=1; a[y:y+h,x+w-k:x+w]=1
                elif family==2: a[y:y+k,x:x+w]=1; a[y+h-k:y+h,x:x+w]=1; a[y:y+h,x:x+k]=1
                else: a[y:y+k,x:x+k]=1; a[y+h-k:y+h,x+w-k:x+w]=1; a[y:y+h,x+max(k+1,w//2):x+max(k+1,w//2)+max(3,k//2)]=1
            a=np.rot90(a,rotation).copy(); sid=f'sz09_d{g:03d}_t{t}'; sha=digest(a)
            if sha in seen: raise ValueError('Duplicate procedural target')
            seen.add(sha); arrays[sid]=a
            rows.append(dict(sample=sid,design=f'sz09-design-{g:03d}',partition='train' if g in train else 'validation' if g in val else 'test',family=family,width_px=width,rotation=rotation,sha256=sha))
    return arrays,rows


def verify_designs(arrays,rows,prior=()):
    if len(rows)!=len(arrays) or len({r['sample'] for r in rows})!=len(rows): raise ValueError('Invalid manifest pairing')
    seen=set(prior); groups={}
    for r in rows:
        a=arrays[r['sample']]; sha=digest(a)
        if a.shape!=(64,64) or a.dtype!=bool or not a.any() or sha!=r['sha256'] or sha in seen: raise ValueError('Invalid or duplicate target')
        seen.add(sha); groups.setdefault(r['design'],set()).add(r['partition'])
    if any(len(v)!=1 for v in groups.values()): raise ValueError('Design leakage')
    if set(r['partition'] for r in rows)!={'train','validation','test'}: raise ValueError('Missing partition')
    return {p:sorted({r['design'] for r in rows if r['partition']==p}) for p in ('train','validation','test')}


class AblatedEnv(HistoryEnv):
    """Same network shape and physical state; remove channels, not physics."""
    def __init__(self,target,mask,mode='full'):
        super().__init__(target,mask)
        if mode not in ('full','no-metrology','coarse'): raise ValueError('Unknown observation mode')
        self.mode=mode
    def _obs(self,o):
        z=super()._obs(o)
        if self.mode=='full': return z
        h=z.history.copy(); h[2]=0
        if self.mode=='coarse': h[:]=0
        return HistoryObservation(z.base,h)


def utility(info):
    return float(info['iou']-.18*(info['defects']>0)+.2*info['passed'])


@dataclass
class Ledger:
    limit:int
    used:int=0
    def charge(self):
        if self.used>=self.limit: raise RuntimeError('Simulation budget exhausted')
        self.used+=1


def rollout(env,policy,seed,noise,sensor,ledger=None):
    if ledger is not None: ledger.charge()
    o=env.reset(seed,noise,sensor); actions=[]
    while o.stage!=2:
        a=int(policy(o)); actions.append(a); o,r,_,info=env.step(a)
    return dict(seed=seed,actions=actions,reward=r,**info)


def fixed(a,b): return lambda o: a if o.stage==0 else b


def collapse(rows):
    """Action concentration, entropy and exact fixed-recipe diagnostic; no threshold inference."""
    if not rows: raise ValueError('No policy trials')
    a=np.array([r['actions'] for r in rows],int)
    if a.shape!=(len(rows),2) or np.any((a[:,0]<0)|(a[:,0]>=5)|(a[:,1]<0)|(a[:,1]>=3)): raise ValueError('Invalid action trace')
    counts=np.bincount(3*a[:,0]+a[:,1],minlength=15); p=counts[counts>0]/len(a)
    return dict(unique_recipes=int((counts>0).sum()),dominant_fraction=float(p.max()),entropy_bits=float(-np.sum(p*np.log2(p))),fixed=bool(len(p)==1),recipe_counts=counts.reshape(5,3).tolist())


def grouped_bootstrap(delta,seed=90101,resamples=2000):
    """One row per design, columns = paired trials (including sibling tiles).
    Resample groups then trials within groups. Conditional on policy seeds/model.
    """
    x=np.asarray(delta,float)
    if x.ndim!=2 or min(x.shape)<2 or not np.isfinite(x).all() or not 1<=resamples<=100000: raise ValueError('Invalid bootstrap inputs')
    rng=np.random.default_rng(seed); n,m=x.shape
    if resamples*n*m>20_000_000: raise ValueError('Bootstrap resource limit')
    g=rng.integers(n,size=(resamples,n,1)); t=rng.integers(m,size=(resamples,n,m)); v=x[g,t].mean(axis=(1,2))
    return dict(mean=float(x.mean()),interval=np.quantile(v,[.025,.975]).tolist(),designs=n,resamples=resamples,seed=seed)


class ModelController:
    """Supervised outcome model using only observable features at inference."""
    def __init__(self,weights,dose): self.weights=np.asarray(weights); self.dose=int(dose)
    def __call__(self,o): return self.dose if o.stage==0 else int(np.argmax(control_features(o)@self.weights))


def fit_model(envs,budget,seed):
    if budget<15 or budget%15: raise ValueError('Model budget must be a positive multiple of 15')
    ledger=Ledger(budget); rng=np.random.default_rng(seed+90100); X=[]; Y=[]
    for i in range(budget//15):
        j=int(rng.integers(len(envs))); _,e=envs[j]; noise,sensor=randomized(rng); s=fresh_seed('model',seed,i,j)
        for a in range(5):
            y=[]; f=None
            for b in range(3):
                ledger.charge(); e.reset(s,noise,sensor); o,_,_,_=e.step(a); cur=control_features(o)
                if f is None: f=cur
                else: np.testing.assert_array_equal(f,cur)
                _,_,_,info=e.step(b); y.append(utility(info))
            X.append(f); Y.append(y)
    X=np.array(X); Y=np.array(Y); w=np.linalg.solve(X.T@X+.1*np.eye(X.shape[1]),X.T@Y)
    return w,ledger.used

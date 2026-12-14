"""History-aware, constrained risk-sensitive PPO for the two-stage proxy fab.
No privileged state is passed to policies. Checkpoints resume at episode boundaries,
including incomplete on-policy batches. CPU determinism is environment-specific.
"""
from dataclasses import dataclass, asdict, replace
import hashlib, json
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
import torch
from torch import nn
from torch.distributions import Categorical
from .contracts import integer, finite
from .learning import ManufacturingEnv, masked, tensor
from .stochastic import NoiseConfig
from .stochastic_demo import MILD, STRESS
from .risk import lower_cvar

OBS_SIZE=25+3*64

def seed_for(partition,run,index,layout=0):
    return int(np.random.SeedSequence([{'train':801,'validation':802,'test':803,'baseline':804}[partition],*[integer(v,'seed field',0) for v in (run,index,layout)]]).generate_state(1,dtype=np.uint64)[0])

def coarse(image):
    a=np.asarray(image,dtype=float)
    if a.shape!=(64,64) or not np.isfinite(a).all(): raise ValueError('Expected finite 64x64 image')
    return a.reshape(8,8,8,8).mean(axis=(1,3)).astype(np.float32)

@dataclass(frozen=True)
class Sensor:
    blur_px:float=1.5
    read_sd:float=.025
    def __post_init__(self):
        for k in ('blur_px','read_sd'):
            v=finite(getattr(self,k),k)
            if not 0<=v<=5: raise ValueError('Sensor outside supported range')
            object.__setattr__(self,k,v)
    def measure(self,opening,seed):
        rng=np.random.default_rng(np.random.SeedSequence(integer(seed,'seed',0),spawn_key=(8017,)))
        a=coarse(gaussian_filter(np.asarray(opening,dtype=float),self.blur_px,mode='constant'))
        return np.clip(a+rng.normal(0,self.read_sd,a.shape),0,1).astype(np.float32)

@dataclass(frozen=True)
class HistoryObservation:
    base:object
    history:np.ndarray
    def __post_init__(self):
        a=np.array(self.history,dtype=np.float32,copy=True)
        if a.shape!=(3,8,8) or not np.isfinite(a).all() or np.any((a<0)|(a>1)): raise ValueError('Invalid metrology history')
        a.setflags(write=False); object.__setattr__(self,'history',a)
    @property
    def stage(self): return self.base.stage
    def vector(self): return np.concatenate((self.base.vector(),self.history.ravel()))
    def valid(self): return self.base.valid()

class HistoryEnv:
    """Retains pre-exposure target/mask summaries and last noisy resist snapshot.
    Sensor is a synthetic instrument (160 nm bins, Gaussian PSF, read noise).
    No final image or true disturbance is returned as an observation.
    """
    def __init__(self,target,mask):
        self.base=ManufacturingEnv(target,mask)
        self.public=np.stack([coarse(target),coarse(mask)])
    def reset(self,seed,noise=NoiseConfig(),sensor=Sensor()):
        self.seed=seed; self.sensor=sensor; self.last=np.zeros((8,8),np.float32)
        return self._obs(self.base.reset(seed,noise))
    def _obs(self,o): return HistoryObservation(o,np.concatenate((self.public,self.last[None])))
    def step(self,a):
        o,r,done,info=self.base.step(a)
        if o.stage==1: self.last=self.sensor.measure(self.base._engine.state.opening,self.seed)
        return self._obs(o),r,done,info

@dataclass(frozen=True)
class RiskConfig:
    alpha:float=.2
    tail_weight:float=.35
    topology_failure_limit:float=.2
    rejection_limit:float=.5
    dual_lr:float=.08
    dual_cap:float=2.
    def __post_init__(self):
        for k in ('alpha','tail_weight','topology_failure_limit','rejection_limit','dual_lr','dual_cap'):
            object.__setattr__(self,k,finite(getattr(self,k),k))
        if not 0<self.alpha<=1 or not 0<=self.tail_weight<=1 or not 0<=self.topology_failure_limit<=1 or not 0<=self.rejection_limit<=1 or self.dual_lr<=0 or self.dual_cap<=0: raise ValueError('Invalid risk configuration')

def risk_returns(ious,defects,accepted,dual,config=RiskConfig()):
    """Empirical lower-tail shortfall utility at the batch alpha quantile.
    CVaR(X)=max_q q-E[(q-X)+]/alpha; q is held fixed for policy update.
    Costs are topology failure and joint rejection, not capped defect counts.
    """
    x=np.asarray(ious,float); d=np.asarray(defects); a=np.asarray(accepted,bool); l=np.asarray(dual,float)
    if x.ndim!=1 or not len(x) or d.shape!=x.shape or a.shape!=x.shape or l.shape!=(2,) or not np.isfinite(x).all() or not np.isfinite(l).all() or np.any((x<0)|(x>1)) or np.any(d<0) or np.any(l<0): raise ValueError('Invalid risk samples')
    q=float(np.sort(x)[max(0,int(np.ceil(config.alpha*len(x)))-1)])
    costs=np.stack((d>0,~a),axis=1).astype(float)
    utility=(1-config.tail_weight)*x+config.tail_weight*(q-np.maximum(q-x,0)/config.alpha)-costs@l
    return utility,costs,q

def dual_update(dual,costs,config):
    return np.clip(np.asarray(dual)+config.dual_lr*(np.asarray(costs).mean(axis=0)-[config.topology_failure_limit,config.rejection_limit]),0,config.dual_cap)

class HistoryNetwork(nn.Module):
    def __init__(self):
        super().__init__(); self.body=nn.Sequential(nn.Linear(OBS_SIZE,64),nn.Tanh(),nn.Linear(64,48),nn.Tanh()); self.head=nn.Linear(48,5); self.value=nn.Linear(48,1)
    def forward(self,x):
        h=self.body(x); return self.head(h),self.value(h).squeeze(-1)

class RiskPPO:
    def __init__(self,seed,robust=True,config=RiskConfig()):
        self.seed=integer(seed,'seed',0); self.robust=bool(robust); self.config=config
        # Initialization is isolated from other users of the global torch RNG.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed); self.net=HistoryNetwork()
        self.opt=torch.optim.Adam(self.net.parameters(),lr=.001)
        self.rng=np.random.default_rng(seed); self.generator=torch.Generator().manual_seed(seed+1)
        self.dual=np.array([.05,.05]) if robust else np.zeros(2)
        self.pending=[]; self.updates=0; self.batches=0
    def act(self,o,training=False):
        if not o.valid().any(): raise ValueError('Terminal observation')
        with torch.no_grad():
            logits,v=self.net(tensor(o.vector())); dist=Categorical(logits=masked(logits,torch.as_tensor(o.valid())))
            a=torch.multinomial(dist.probs,1,generator=self.generator).squeeze(0) if training else dist.logits.argmax()
            return int(a),float(dist.log_prob(a)),float(v)
    def add_episode(self,steps,r,info):
        if len(steps)!=2: raise ValueError('Two-step episode required')
        self.pending.append(dict(steps=[(o.vector().tolist(),o.valid().tolist(),int(a),float(lp),float(v)) for o,a,lp,v in steps],reward=float(r),iou=float(info['iou']),defects=int(info['defects']),passed=bool(info['passed'])))
    def learn(self):
        if not self.pending: raise ValueError('Empty batch')
        p=self.pending; self.pending=[]
        x=np.array([r['iou'] for r in p]); d=np.array([r['defects'] for r in p]); a=np.array([r['passed'] for r in p]); olddual=self.dual.copy()
        ret,costs,q=risk_returns(x,d,a,self.dual,self.config)
        if not self.robust: ret=np.array([r['reward'] for r in p])
        else: self.dual=dual_update(self.dual,costs,self.config)
        rows=[(*step,float(y)) for ep,y in zip(p,ret) for step in ep['steps']]
        ob,mask,act,lp,v,y=(np.stack(s) for s in zip(*rows)); ob=tensor(ob); mask=torch.as_tensor(mask); act=torch.as_tensor(act,dtype=torch.long); lp=tensor(lp); y=tensor(y); advantage=y-tensor(v); advantage=(advantage-advantage.mean())/(advantage.std(unbiased=False)+1e-8)
        losses=[]
        for _ in range(4):
            for ix in np.array_split(self.rng.permutation(len(ob)),max(1,len(ob)//64)):
                logits,val=self.net(ob[ix]); dist=Categorical(logits=masked(logits,mask[ix])); ratio=(dist.log_prob(act[ix])-lp[ix]).exp()
                loss=-torch.minimum(ratio*advantage[ix],ratio.clamp(.8,1.2)*advantage[ix]).mean()+.5*(val-y[ix]).square().mean()-.01*dist.entropy().mean()
                self.opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(self.net.parameters(),1.); self.opt.step(); self.updates+=1; losses.append(float(loss.detach()))
        self.batches+=1
        return dict(loss=float(np.mean(losses)),mean_iou=float(x.mean()),cvar=lower_cvar(x,self.config.alpha),acceptance=float(a.mean()),topology_failure=float(costs[:,0].mean()),dual_before=olddual.tolist(),dual=self.dual.tolist(),quantile=q)
    def save(self,path,session):
        """Trusted local weights-only load; atomic replacement at episode boundary."""
        path=Path(path); tmp=path.with_suffix(path.suffix+'.tmp')
        torch.save(dict(schema=1,seed=self.seed,robust=self.robust,config=asdict(self.config),model=self.net.state_dict(),optimizer=self.opt.state_dict(),rng=json.dumps(self.rng.bit_generator.state),generator=self.generator.get_state(),dual=self.dual.tolist(),pending=self.pending,updates=self.updates,batches=self.batches,session=session),tmp); tmp.replace(path)
    @classmethod
    def load(cls,path):
        s=torch.load(path,map_location='cpu',weights_only=True)
        if s['schema']!=1: raise ValueError('Unsupported checkpoint')
        a=cls(s['seed'],s['robust'],RiskConfig(**s['config'])); a.net.load_state_dict(s['model']); a.opt.load_state_dict(s['optimizer']); a.rng.bit_generator.state=json.loads(s['rng']); a.generator.set_state(s['generator']); a.dual=np.array(s['dual']); a.pending=s['pending']; a.updates=s['updates']; a.batches=s['batches']; return a,s['session']

def randomized(rng):
    """Independent parameter scales (not a single latent severity), uncalibrated."""
    fields=('focus_sd_nm','dose_log_sd','overlay_sd_nm','spatial_dose_log_sd','threshold_log_sd','metrology_ratio_sd','dose_corr_nm','threshold_corr_nm')
    v={k:float(rng.uniform(min(getattr(MILD,k),getattr(STRESS,k))*.8,max(getattr(MILD,k),getattr(STRESS,k))*1.2)) for k in fields}
    v['photons_per_unit']=float(np.exp(rng.uniform(np.log(80),np.log(500))))
    return NoiseConfig(**v),Sensor(float(rng.uniform(1,2)),float(rng.uniform(.01,.06)))

def schedule(i,n,rng,curriculum):
    # Always consume the random domain draws, even when curriculum replaces them.
    noise,sensor=randomized(rng)
    if curriculum and i<n//4: return 'quiet',NoiseConfig(),Sensor(1.5,.01)
    if curriculum and i<n//2: return 'mild',MILD,Sensor(1.5,.025)
    return 'randomized',noise,sensor

def fingerprint(envs):
    h=hashlib.sha256()
    for sid,e in envs:
        h.update(sid.encode()); h.update(e.base.target.tobytes()); h.update(e.base.mask.tobytes())
    return h.hexdigest()

def train(envs,seed,episodes,robust=True,curriculum=True,stop=None,resume=None,path=None,batch=32,config=RiskConfig()):
    """Resume exactly at any completed episode, including partial PPO rollout."""
    episodes=integer(episodes,'episodes',1); batch=integer(batch,'batch',1); stop=episodes if stop is None else integer(stop,'stop',0,episodes)
    spec=dict(seed=seed,episodes=episodes,robust=robust,curriculum=curriculum,batch=batch,config=asdict(config),data=fingerprint(envs))
    rng=np.random.default_rng(seed+88000); trace=[]; counts={}; start=0
    if resume is None: agent=RiskPPO(seed,robust,config)
    else:
        agent,s=RiskPPO.load(resume)
        if s['spec']!=spec: raise ValueError('Resume configuration/data mismatch')
        rng.bit_generator.state=json.loads(s['schedule_rng']); start=s['next_episode']; trace=s['trace']; counts=s['counts']
        if not start<=stop: raise ValueError('Stop precedes saved progress')
    for i in range(start,stop):
        name,noise,sensor=schedule(i,episodes,rng,curriculum); counts[name]=counts.get(name,0)+1
        j=int(rng.integers(len(envs))); e=envs[j][1]; o=e.reset(seed_for('train',seed,i,j),noise,sensor); steps=[]
        while o.stage!=2:
            a,lp,v=agent.act(o,True); steps.append((o,a,lp,v)); o,r,done,info=e.step(a)
        agent.add_episode(steps,r,info)
        if (i+1)%batch==0 or i+1==episodes: trace.append(dict(episode=i+1,**agent.learn()))
    session=dict(spec=spec,next_episode=stop,schedule_rng=json.dumps(rng.bit_generator.state),trace=trace,counts=counts)
    if path is not None: agent.save(path,session)
    return agent,session

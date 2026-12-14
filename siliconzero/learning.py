"""Two-step POMDP controllers for the existing discrete stochastic process.
Policy inputs are public target/mask summaries and noisy metrology only.
PyTorch is optional for legacy users; this module requires it.
"""
from collections import deque
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from .contracts import ProcessConfig, ExposureAction, EtchAction, integer, frozen_array
from .stochastic import make_engine, NoiseConfig
from .stochastic_demo import SETTINGS
from .physics import metrics
from .verification import topology, Acceptance

WIDTHS=(3,6,8,4,4)
OBS_SIZE=sum(WIDTHS)
N_ACTIONS=5

def seed_for(partition, run, index, layout=0):
    code={'train':701,'validation':702,'test':703}[partition]
    return int(np.random.SeedSequence([code,integer(run,'run',0),integer(index,'index',0),integer(layout,'layout',0)]).generate_state(1,dtype=np.uint64)[0])

@dataclass(frozen=True)
class PublicObservation:
    stage: int
    dose: int
    area: int
    target_bin: int
    mask_bin: int
    def __post_init__(self):
        for name,n in zip(('stage','dose','area','target_bin','mask_bin'),WIDTHS):
            integer(getattr(self,name),name,0,n-1)
        if self.stage==0 and (self.dose!=5 or self.area!=7): raise ValueError('Premature observation')
        if self.stage!=0 and (self.dose==5 or self.area==7): raise ValueError('Missing metrology')
    def key(self): return (self.stage,self.dose,self.area,self.target_bin,self.mask_bin)
    def vector(self):
        return np.concatenate([np.eye(n,dtype=np.float32)[v] for v,n in zip(self.key(),WIDTHS)])
    def valid(self): return np.arange(N_ACTIONS)<(5 if self.stage==0 else 3 if self.stage==1 else 0)

class ManufacturingEnv:
    """Explicit reset, two transitions, no hidden realization returned to policy."""
    def __init__(self,target,mask):
        self.target=frozen_array(target,binary=True); self.mask=frozen_array(mask,binary=True)
        if self.target.shape!=(64,64) or self.mask.shape!=self.target.shape or not self.target.any(): raise ValueError('Expected nonempty 64x64 target and matching mask')
        self._engine=None
        self.target_bin=int(np.digitize(self.target.mean(),[.1,.2,.35]))
        self.mask_bin=int(np.digitize(self.mask.sum()/self.target.sum(),[.85,1.05,1.2]))
    def _public(self,ob):
        stage,_,dose,area=ob.encode()
        return PublicObservation(int(stage),int(dose),int(area),self.target_bin,self.mask_bin)
    def reset(self,seed,noise=NoiseConfig()):
        self._engine=make_engine(self.target,self.mask,ProcessConfig(),SETTINGS,noise,seed)
        self.observation=self._public(self._engine.observe()); return self.observation
    def step(self,action):
        if self._engine is None or self.observation.stage==2: raise RuntimeError('Reset required')
        a=integer(action,'action',0,4 if self.observation.stage==0 else 2)
        transition=self._engine.step(ExposureAction(a) if self.observation.stage==0 else EtchAction(a))
        self.observation=self._public(transition.observation)
        if not transition.terminated: return self.observation,0.,False,{}
        g=metrics(self.target,self._engine.state.final); t=topology(self.target,self._engine.state.final)
        defects=sum(t[k] for k in ('missing_components','split_components','merged_components','extraneous_components'))
        passed=Acceptance().passes(g,t)
        reward=float(g['iou']-.03*min(defects,5)+.1*passed)
        return self.observation,reward,True,dict(iou=g['iou'],passed=passed,defects=defects)

class Replay:
    def __init__(self,capacity=4096): self.data=deque(maxlen=integer(capacity,'capacity',1))
    def add(self,o,a,r,n,done):
        if not o.valid()[integer(a,'action',0,4)] or bool(done)!=(n.stage==2): raise ValueError('Invalid transition')
        self.data.append((o.vector(),a,r,n.vector(),done,n.valid()))
    def sample(self,n,rng):
        ix=rng.choice(len(self.data),size=integer(n,'batch',1,len(self.data)),replace=False)
        return tuple(np.stack(v) for v in zip(*(self.data[i] for i in ix)))
    def __len__(self): return len(self.data)

class Network(nn.Module):
    def __init__(self,actor_critic=False):
        super().__init__(); self.body=nn.Sequential(nn.Linear(OBS_SIZE,48),nn.Tanh(),nn.Linear(48,48),nn.Tanh())
        self.head=nn.Linear(48,N_ACTIONS); self.value=nn.Linear(48,1) if actor_critic else None
    def forward(self,x):
        h=self.body(x); logits=self.head(h)
        return (logits,self.value(h).squeeze(-1)) if self.value is not None else logits

def masked(logits,valid): return logits.masked_fill(~valid,-1e9)
def tensor(x): return torch.as_tensor(x,dtype=torch.float32)

class DQN:
    def __init__(self,seed):
        torch.manual_seed(seed); self.rng=np.random.default_rng(seed); self.net=Network(); self.target=Network(); self.target.load_state_dict(self.net.state_dict()); self.opt=torch.optim.Adam(self.net.parameters(),lr=.001); self.replay=Replay(); self.updates=0
    def act(self,o,epsilon=0.):
        if not o.valid().any(): raise ValueError('Terminal observation')
        if epsilon and self.rng.random()<epsilon: return int(self.rng.choice(np.flatnonzero(o.valid())))
        with torch.no_grad(): return int(masked(self.net(tensor(o.vector())),torch.as_tensor(o.valid())).argmax())
    def learn(self):
        if len(self.replay)<64: return None
        x,a,r,y,done,valid=self.replay.sample(64,self.rng)
        q=self.net(tensor(x)).gather(1,torch.as_tensor(a,dtype=torch.long)[:,None]).squeeze(1)
        with torch.no_grad():
            v=masked(self.target(tensor(y)),torch.as_tensor(valid)).max(1).values
            target=tensor(r)+torch.where(torch.as_tensor(done),torch.zeros_like(v),v)
        loss=nn.functional.smooth_l1_loss(q,target); self.opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(self.net.parameters(),1.); self.opt.step(); self.updates+=1
        if self.updates%50==0: self.target.load_state_dict(self.net.state_dict())
        return float(loss.detach())

class PPO:
    def __init__(self,seed):
        torch.manual_seed(seed); self.net=Network(True); self.opt=torch.optim.Adam(self.net.parameters(),lr=.001); self.rng=np.random.default_rng(seed); self.buffer=[]; self.updates=0
    def act(self,o,training=False):
        if not o.valid().any(): raise ValueError('Terminal observation')
        with torch.no_grad():
            logits,v=self.net(tensor(o.vector())); dist=Categorical(logits=masked(logits,torch.as_tensor(o.valid())))
            a=dist.sample() if training else dist.logits.argmax()
            return int(a),float(dist.log_prob(a)),float(v)
    def add_episode(self,steps,terminal_reward):
        # gamma=1, exactly two transitions; Monte Carlo returns, no bootstrap at terminal.
        self.buffer.extend((o.vector(),o.valid(),a,logp,v,terminal_reward) for o,a,logp,v in steps)
    def learn(self):
        if not self.buffer: return None
        x,m,a,old,v,ret=(np.stack(s) for s in zip(*self.buffer)); self.buffer.clear()
        x=tensor(x); m=torch.as_tensor(m); a=torch.as_tensor(a,dtype=torch.long); old=tensor(old); ret=tensor(ret); adv=ret-tensor(v); adv=(adv-adv.mean())/(adv.std(unbiased=False)+1e-8)
        losses=[]
        for _ in range(4):
            for ix in np.array_split(self.rng.permutation(len(x)),max(1,len(x)//64)):
                logits,val=self.net(x[ix]); dist=Categorical(logits=masked(logits,m[ix])); ratio=(dist.log_prob(a[ix])-old[ix]).exp()
                policy=-torch.minimum(ratio*adv[ix],ratio.clamp(.8,1.2)*adv[ix]).mean(); loss=policy+.5*(val-ret[ix]).square().mean()-.01*dist.entropy().mean()
                self.opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(self.net.parameters(),1.); self.opt.step(); self.updates+=1; losses.append(float(loss.detach()))
        return float(np.mean(losses))

class Tabular:
    def __init__(self,seed): self.q={}; self.rng=np.random.default_rng(seed)
    def values(self,o): return self.q.setdefault(o.key(),np.zeros(N_ACTIONS))
    def act(self,o,epsilon=0.):
        valid=np.flatnonzero(o.valid())
        if not len(valid): raise ValueError('Terminal observation')
        if epsilon and self.rng.random()<epsilon: return int(self.rng.choice(valid))
        return int(valid[np.argmax(self.q.get(o.key(),np.zeros(N_ACTIONS))[valid])])
    def update(self,o,a,r,n,done):
        q=self.values(o); target=r if done else r+max(self.values(n)[n.valid()]); q[a]+=.15*(target-q[a])

def checkpoint(agent,path,metadata):
    if not isinstance(agent,(DQN,PPO)): raise TypeError('Neural checkpoint only')
    torch.save(dict(schema=1,kind='dqn' if isinstance(agent,DQN) else 'ppo',model=agent.net.state_dict(),metadata=metadata),path)

def load_policy(path):
    state=torch.load(path,map_location='cpu',weights_only=True)
    if state['schema']!=1 or state['kind'] not in ('dqn','ppo'): raise ValueError('Unsupported checkpoint')
    net=Network(state['kind']=='ppo'); net.load_state_dict(state['model']); net.eval()
    def policy(o):
        if not o.valid().any(): raise ValueError('Terminal observation')
        with torch.no_grad():
            out=net(tensor(o.vector())); logits=out[0] if state['kind']=='ppo' else out
            return int(masked(logits,torch.as_tensor(o.valid())).argmax())
    return policy,state['metadata']

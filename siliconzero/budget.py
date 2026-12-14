"""Equal forward-equivalent budgets on a fixed inverse problem.
One forward evaluation = 1; one value+adjoint = 2. Not equal wall time.
"""
import time
import numpy as np
from .inverse import bayesian_search, biased_mask

class BudgetOracle:
    def __init__(self,problem,budget):
        if not isinstance(budget,int) or isinstance(budget,bool) or budget<4: raise ValueError('Budget must be integer >=4')
        self.problem=problem; self.budget=budget; self.units=0; self.forward_calls=0; self.gradient_calls=0; self.best=None; self.best_value=float('inf'); self.history=[]
    def call(self,p,gradient=False):
        cost=2 if gradient else 1
        if self.units+cost>self.budget: raise RuntimeError('Budget exceeded')
        v,g=self.problem.value_grad(p,gradient=gradient); self.units+=cost; self.forward_calls+=1; self.gradient_calls+=int(gradient)
        if v<self.best_value: self.best_value=v; self.best=np.array(p,copy=True)
        self.history.append({'units':self.units,'loss':v,'best_loss':self.best_value,'gradient':gradient})
        return v,g

def equal_budget(problem,method,budget=40,seed=42):
    """Identical start, objective, corners, dose, tiles and budget. GD/Adam
    search full tile space; random and GP-EI share signed-distance subspace."""
    if method not in ('gd','adam','random','gp-ei'): raise ValueError('Unknown method')
    oracle=BudgetOracle(problem,budget); rng=np.random.default_rng(seed); p=problem.grid.initial(problem.target).clip(.05,.95); start=time.perf_counter()
    oracle.call(p)
    if method in ('gd','adam'):
        a=np.zeros_like(p); b=a.copy(); i=0
        while oracle.units+2<=budget:
            _,g=oracle.call(p,True); i+=1
            if method=='gd': p=np.clip(p-2*g*p.size,0,1)
            else:
                a=.9*a+.1*g; b=.999*b+.001*g*g
                p=np.clip(p-.06*(a/(1-.9**i))/(np.sqrt(b/(1-.999**i))+1e-8),0,1)
        if oracle.units<budget: oracle.call(p)
    else:
        def fun(x): return oracle.call(biased_mask(problem.target,problem.grid,*x))[0]
        if method=='gp-ei': bayesian_search(fun,[(-4,5),(.15,2.5)],budget=budget-1,seed=seed,pool_size=128)
        else:
            for i in range(budget-1): fun(np.array([.5,1.325]) if i==0 else rng.uniform([-4,.15],[5,2.5]))
    assert oracle.units==budget
    return oracle.best,dict(method=method,seed=seed,budget=budget,units=oracle.units,forward_calls=oracle.forward_calls,gradient_calls=oracle.gradient_calls,best_loss=oracle.best_value,history=oracle.history,seconds=time.perf_counter()-start)

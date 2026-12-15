"""Unified CLI, preserves all prior module-level commands."""
import argparse,json,sys
from pathlib import Path
import numpy as np
from . import __version__
from .release import registry,verify_registry,simulate,load_sample,diagnostics,replay_legacy,audit_continuous
from .continuous import Setpoints
from .stochastic_demo import MILD,STRESS
from .stochastic import NoiseConfig

def main(argv=None):
    p=argparse.ArgumentParser(prog='siliconzero',description='Uncalibrated computational lithography research platform'); p.add_argument('--version',action='version',version=__version__); p.add_argument('--results',type=Path,default=Path('results')); sub=p.add_subparsers(dest='cmd',required=True)
    for name in ('doctor','registry','verify','list','audit','replay-legacy'): sub.add_parser(name)
    b=sub.add_parser('benchmark'); b.add_argument('--trials',type=int,default=3); b.add_argument('--power',type=int,default=4)
    s=sub.add_parser('simulate'); s.add_argument('sample'); s.add_argument('--dose',type=float,default=1.6); s.add_argument('--focus',type=float,default=0); s.add_argument('--x',type=float,default=0); s.add_argument('--y',type=float,default=0); s.add_argument('--etch',type=int,choices=(0,1,2),default=1); s.add_argument('--seed',type=int,default=42); s.add_argument('--noise',choices=('quiet','mild','stress'),default='quiet'); s.add_argument('--arrays',type=Path)
    f=sub.add_parser('frontend'); f.add_argument('--output',type=Path,default=Path('frontend/index.html'))
    q=sub.add_parser('recovery'); q.add_argument('--layouts',type=int,default=4); q.add_argument('--trials',type=int,default=12); q.add_argument('--steps',type=int,default=16); q.add_argument('--polish',type=int,default=18); q.add_argument('--power',type=int,default=4); q.add_argument('--diagnostic-trials',type=int,default=4)
    sub.add_parser('audit-recovery')
    t=sub.add_parser('topology'); t.add_argument('--groups',type=int,default=12); t.add_argument('--trials',type=int,default=8); t.add_argument('--steps',type=int,default=8); t.add_argument('--polish',type=int,default=6); t.add_argument('--diagnostic-trials',type=int,default=2)
    sub.add_parser('audit-topology')
    c=sub.add_parser('resist'); c.add_argument('--groups',type=int,default=6); c.add_argument('--trials',type=int,default=4); c.add_argument('--steps',type=int,default=6); c.add_argument('--polish',type=int,default=3)
    sub.add_parser('audit-resist')
    k=sub.add_parser('reaction'); k.add_argument('--groups',type=int,default=6); k.add_argument('--trials',type=int,default=4); k.add_argument('--rounds',type=int,default=2)
    sub.add_parser('audit-reaction')
    n=sub.add_parser('chemical'); n.add_argument('--groups',type=int,default=8); n.add_argument('--trials',type=int,default=4); n.add_argument('--rounds',type=int,default=4)
    sub.add_parser('audit-chemical')
    z=sub.add_parser('development'); z.add_argument('--groups',type=int,default=10); z.add_argument('--trials',type=int,default=4); z.add_argument('--rounds',type=int,default=3)
    sub.add_parser('audit-development')
    a=p.parse_args(argv); r=a.results; status=0
    if a.cmd=='doctor': result=diagnostics()
    elif a.cmd=='registry':
        result=registry(r); (r/'registry.json').write_text(json.dumps(result,indent=2)+'\n'); result=dict(records=len(result['records']),path=str(r/'registry.json'))
    elif a.cmd in ('verify','list'):
        reg=json.loads((r/'registry.json').read_text()); result=verify_registry(r,reg) if a.cmd=='verify' else [dict(id=x['id'],files=len(x['files'])) for x in reg['records']]; status=int(a.cmd=='verify' and not result['verified'])
    elif a.cmd=='audit': result=audit_continuous(json.loads((r/'mvp10/continuous.json').read_text()),json.loads((r/'mvp10/candidates.json').read_text())); status=int(not result['verified'])
    elif a.cmd=='replay-legacy': result=replay_legacy(r); status=int(not result['identical'])
    elif a.cmd=='simulate':
        t,m,_=load_sample(r,a.sample); result=simulate(t,m,control=Setpoints(a.dose,a.focus,a.x,a.y),etch=a.etch,seed=a.seed,noise={'quiet':NoiseConfig(),'mild':MILD,'stress':STRESS}[a.noise]); arrays=result.pop('arrays');
        if a.arrays: np.savez_compressed(a.arrays,**arrays)
    elif a.cmd=='benchmark':
        from .release_demo import run
        result=run(r,a.trials,a.power)['summary']
    elif a.cmd=='recovery':
        from .recovery_demo import run
        result=run(r,a.layouts,a.trials,a.steps,a.polish,a.power,a.diagnostic_trials)['summary']
    elif a.cmd=='audit-recovery':
        from .recovery_demo import audit_recovery
        result=audit_recovery(json.loads((r/'mvp11/recovery.json').read_text()),json.loads((r/'mvp11/candidates.json').read_text())); status=int(not result['verified'])
    elif a.cmd=='topology':
        from .topology_demo import run
        result=run(r,a.groups,a.trials,a.steps,a.polish,a.diagnostic_trials)['summary']
    elif a.cmd=='audit-topology':
        from .topology_demo import audit
        result=audit(json.loads((r/'mvp12/topology.json').read_text()),json.loads((r/'mvp12/candidates.json').read_text())); status=int(not result['verified'])
    elif a.cmd=='resist':
        from .resist_demo import run
        result=run(r,a.groups,a.trials,a.steps,a.polish)['summary']
    elif a.cmd=='audit-resist':
        from .resist_demo import audit
        result=audit(json.loads((r/'mvp13/resist.json').read_text()),json.loads((r/'mvp13/candidates.json').read_text())); status=int(not result['verified'])
    elif a.cmd=='reaction':
        from .reaction_demo import run
        result=run(r,a.groups,a.trials,a.rounds)['summary']
    elif a.cmd=='audit-reaction':
        from .reaction_demo import audit
        result=audit(json.loads((r/'mvp14/reaction.json').read_text()),json.loads((r/'mvp14/candidates.json').read_text())); status=int(not result['verified'])
    elif a.cmd=='chemical':
        from .chemical_demo import run
        result=run(r,a.groups,a.trials,a.rounds)['summary']
    elif a.cmd=='audit-chemical':
        from .chemical_demo import audit
        result=audit(json.loads((r/'mvp15/chemical.json').read_text()),json.loads((r/'mvp15/candidates.json').read_text())); status=int(not result['verified'])
    elif a.cmd=='development':
        from .development_demo import run
        result=run(r,a.groups,a.trials,a.rounds)['summary']
    elif a.cmd=='audit-development':
        from .development_demo import audit
        result=audit(json.loads((r/'mvp16/development.json').read_text()),json.loads((r/'mvp16/candidates.json').read_text())); status=int(not result['verified'])
    elif a.cmd=='frontend':
        from .development_frontend import build
        build(r,a.output); result=dict(path=str(a.output))
    print(json.dumps(result,indent=2,allow_nan=False)); return status

if __name__=='__main__': sys.exit(main())

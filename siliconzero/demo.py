"""Reproducible typed-engine demonstration with privileged experiment report."""
import argparse
import json
from pathlib import Path
from .core import ProcessEngine, synthetic_scenario
from .contracts import ExposureAction, EtchAction
from .physics import metrics
from .verification import topology, process_window, Acceptance
from .provenance import manifest


def run(seed=42):
    e=ProcessEngine(); s=synthetic_scenario(seed)
    observations=[e.reset(s).encode().tolist()]
    exposure,etch=ExposureAction(4),EtchAction(1)
    transitions=[e.step(exposure),e.step(etch)]
    observations.extend(t.observation.encode().tolist() for t in transitions)
    return dict(provenance=manifest(e),observations=observations,
                rewards=[t.reward for t in transitions],
                geometry=metrics(s.target,e.state.final),topology=topology(s.target,e.state.final),
                process_window=process_window(e,s,exposure,etch,[-160,-80,0,80,160],[.8,.9,1.,1.1,1.2],Acceptance(.9)),
                caution='Uncalibrated model. Example seed and corner grid are illustrative; not a yield estimate.')


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--seed',type=int,default=42); p.add_argument('--output',type=Path)
    args=p.parse_args(); data=json.dumps(run(args.seed),indent=2,allow_nan=False)+'\n'
    if args.output: args.output.parent.mkdir(parents=True,exist_ok=True); args.output.write_text(data)
    print(data,end='')

if __name__=='__main__': main()

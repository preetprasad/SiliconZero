"""JSON-serialisable privileged provenance. Never put into online policy info."""
from dataclasses import asdict
import hashlib
import json
import platform
import sys
import numpy as np
import scipy
from . import __version__
from .contracts import SCHEMA_VERSION


def digest_json(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def manifest(engine):
    s = engine.state
    sc = s.scenario
    inputs = dict(schema_version=SCHEMA_VERSION, model_id=engine.backend.model_id,
                  config=asdict(engine.config),scenario=dict(seed=sc.seed,family=sc.family,
                  disturbance=asdict(sc.disturbance),target_sha256=hashlib.sha256(sc.target.tobytes()).hexdigest()),
                  units=dict(length='nm',focus='nm',pixel='nm',dose='relative dimensionless',etch_bias='pixels',intensity='relative dimensionless'),
                  model_status='uncalibrated educational F0')
    if callable(getattr(engine.backend, 'provenance', None)):
        inputs['backend_config'] = engine.backend.provenance()
        inputs['model_status'] = 'uncalibrated scalar thin-mask partially coherent optics; F0 resist and etch'
    actions = dict(exposure_index=None if s.exposure is None else s.exposure.index,
                   etch_index=None if s.etch is None else s.etch.index)
    return dict(inputs=inputs, input_sha256=digest_json(inputs), actions=actions,
                run_sha256=digest_json(dict(inputs=inputs,actions=actions)),
                final_sha256=None if s.final is None else hashlib.sha256(s.final.tobytes()).hexdigest(),
                software=dict(siliconzero=__version__,python=sys.version.split()[0],numpy=np.__version__,scipy=scipy.__version__,platform=platform.platform()))

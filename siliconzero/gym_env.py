"""Optional Gymnasium adapter. Install with pip install -e '.[gym,test]'."""
import numpy as np
try:
    import gymnasium as gym
    from gymnasium import spaces
except ModuleNotFoundError as exc:
    if exc.name != 'gymnasium': raise
    raise ImportError("Gymnasium adapter requires the 'gym' extra: pip install -e '.[gym]'") from exc
from .contracts import Stage, ExposureAction, EtchAction, integer
from .core import ProcessEngine, synthetic_scenario

class SiliconGymEnv(gym.Env):
    """Two-step POMDP. Action [dose index, etch index]; only active component used.

    Every MultiDiscrete action is valid at either nonterminal stage. Observations
    encode [stage, family, dose index or 5, area bin or 7]. Info never exposes
    scenario seed, true focus, drift, target, or private simulator state.
    """
    metadata = {'render_modes': []}
    def __init__(self):
        super().__init__()
        self.action_space = spaces.MultiDiscrete([5,3])
        self.observation_space = spaces.MultiDiscrete([3,3,6,8])
        self._engine = ProcessEngine()
    def reset(self, *, seed=None, options=None):
        if seed is not None: seed = integer(seed,'seed',0)
        if options: raise ValueError('No reset options supported')
        super().reset(seed=seed)
        scenario_seed = int(self.np_random.integers(0,2**63-1))
        obs = self._engine.reset(synthetic_scenario(scenario_seed))
        return obs.encode(), {}
    def step(self, action):
        a = np.asarray(action)
        if a.dtype.kind not in 'iu' or not self.action_space.contains(a): raise ValueError('Expected integer action in MultiDiscrete([5,3])')
        stage = self._engine.state.stage
        action = ExposureAction(a[0]) if stage == Stage.EXPOSURE else EtchAction(a[1])
        t = self._engine.step(action)
        return t.observation.encode(), t.reward, t.terminated, t.truncated, {}

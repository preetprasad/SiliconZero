import numpy as np
import pytest
gym=pytest.importorskip('gymnasium')
from gymnasium.utils.env_checker import check_env
from siliconzero.gym_env import SiliconGymEnv

def test_checker():
    check_env(SiliconGymEnv(),skip_render_check=True)

def test_seeded_rollout_and_space():
    e=SiliconGymEnv()
    def run():
        o,i=e.reset(seed=19); assert e.observation_space.contains(o) and i=={}
        result=[o.tolist()]
        for a in ([4,0],[0,1]):
            o,r,t,tr,i=e.step(a); assert e.observation_space.contains(o) and i=={}
            result.append((o.tolist(),r,t,tr))
        assert t and not tr
        return result
    assert run()==run()

def test_invalid_actions_and_terminal():
    e=SiliconGymEnv(); e.reset(seed=1)
    for a in ([5,0],[0,3],[1.2,1],[True,False],[1]):
        with pytest.raises(ValueError): e.step(a)
    e.step([4,2]); e.step([0,1])
    with pytest.raises(RuntimeError): e.step([0,1])

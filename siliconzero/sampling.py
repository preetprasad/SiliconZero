"""Legacy synthetic layout and disturbance generator; seeded NumPy RNG."""
import numpy as np

def sample_components(seed):
    rng = np.random.default_rng(seed)
    family = int(rng.integers(3))
    t = np.zeros((64, 64), dtype=bool)
    w = int(rng.integers(5, 10))
    x, y = rng.integers(-3, 4, size=2)
    if family == 0:
        for k in (10, 25, 40):
            t[12+y:52+y, k+x:k+x+w] = True
    elif family == 1:
        for j in (13, 32, 48):
            for k in (13, 32, 48):
                t[j+y:j+y+w, k+x:k+x+w] = True
    else:
        t[13+y:46+y, 13+x:13+x+w] = True
        t[38+y:38+y+w, 13+x:48+x] = True
        t[13+y:13+y+w, 32+x:48+x] = True
    focus = rng.uniform(-160, 160)
    drift = rng.uniform(.8, 1.2)
    return family, t, float(focus), float(drift)


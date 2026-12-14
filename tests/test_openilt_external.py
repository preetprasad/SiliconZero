"""Independent external test; no stand-in implementation or fallback."""
import os
from pathlib import Path
import numpy as np
import pytest
from siliconzero.openilt_adapter import run_openilt

def test_real_openilt_forward():
    root=os.environ.get('SILICONZERO_OPENILT_ROOT')
    if not root: pytest.skip('SILICONZERO_OPENILT_ROOT not set; requires trusted upstream checkout and kernel assets')
    a=np.zeros((128,128),bool); a[30:90,35:90]=True
    result=run_openilt(Path(root),a,a,pixel_nm=1)
    assert result['backend']=='OpenILT exact.LithoSim'
    b=result['arrays']; assert set(b)=={'nominal','maximum','minimum'}
    assert result['metrics']['l2_sum_binary']==np.count_nonzero(a!=(b['nominal']>=.5))
    assert result['metrics']['pvb_pair']['pvb_pixels']==np.count_nonzero((b['maximum']>=.5)!=(b['minimum']>=.5))
    assert result['provenance']['kernel_files']

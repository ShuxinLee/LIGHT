"""Same21assertions, legal queue-value fixture; additional scalar-reset witness."""

import numpy as np
import torch

from tests import test_h32_update_recording as original
from utils.traffic.h32_update_recording_recovery1 import explicit_targets

original.explicit_targets=explicit_targets


class RecordingRecoveryTests(original.RecordingTests):
    def test_explicit_matches_segmented(self) -> None:
        rng=np.random.default_rng(32106); s=rng.normal(size=(18,16,3)); s[:,:,1]=abs(s[:,:,1])
        v=rng.normal(size=s.shape); nxt=rng.normal(size=s.shape)
        v[:,:,1]=abs(v[:,:,1]); nxt[:,:,1]=abs(nxt[:,:,1])
        terminal=[False]*18; terminal[8]=True; reset=[(i+1)%9==0 for i in range(18)]
        expected=explicit_targets(s,v,nxt,terminal,reset)
        got=original.segmented_gae(torch.tensor(s),torch.tensor(v),torch.tensor(nxt),torch.tensor(terminal),torch.tensor(reset))
        for x,y in zip(expected,got): np.testing.assert_allclose(x,y.numpy(),atol=1e-12,rtol=0)

    def test_scalar_reset_independent_forward_witness(self) -> None:
        s=np.array([-1.,-2.,-3.]); v=np.array([.1,.2,.3]); n=np.array([.2,.3,.4])
        adv,target=explicit_targets(s,v,n,[False]*3,[False,True,False])
        expected=np.array([(-1+.99*.2-.1)+.99*.95*(-2+.99*.3-.2),-2+.99*.3-.2,-3+.99*.4-.3])
        np.testing.assert_allclose(adv,expected,atol=1e-12,rtol=0)
        np.testing.assert_allclose(target,expected+v,atol=1e-12,rtol=0)

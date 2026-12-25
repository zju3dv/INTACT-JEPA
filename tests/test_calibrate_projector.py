from types import SimpleNamespace

import pytest
import torch
from torch import nn

from jepa import JEPA
from module import MLP
from tools.calibrate_projector import calibrate_projector_mean


class PixelEncoder(nn.Module):
    def forward(self, pixels, interpolate_pos_encoding):
        return SimpleNamespace(last_hidden_state=pixels.flatten(1).unsqueeze(1))


def _model():
    model = JEPA(
        encoder=PixelEncoder(),
        predictor=nn.Identity(),
        action_encoder=nn.Identity(),
        projector=MLP(2, 2, norm_fn=nn.BatchNorm1d),
        pred_proj=MLP(2, 2, norm_fn=nn.BatchNorm1d),
    )
    with torch.no_grad():
        linear, bn = model.projector.net[:2]
        linear.weight.copy_(torch.eye(2))
        linear.bias.copy_(torch.tensor([0.25, -0.5]))
        bn.running_mean.fill_(99)
    return model.eval()


def test_mean_weights_frames_and_preserves_other_state():
    model = _model()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    frames = torch.arange(12.0).reshape(3, 2, 2, 1, 1)
    batches = [{"pixels": frames[:2]}, {"pixels": frames[2:]}, {"pixels": frames * 100}]
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert calibrate_projector_mean(model, batches, 2) == 6
    expected = torch.tensor([5.25, 5.5])
    torch.testing.assert_close(model.projector.net[1].running_mean, expected)
    for key, value in model.state_dict().items():
        if key != "projector.net.1.running_mean":
            assert torch.equal(value, before[key]), key


def test_invalid_frames_leave_mean_and_hooks_unchanged():
    model = _model()
    bn = model.projector.net[1]
    for batches in ([], [{"pixels": torch.full((1, 1, 2, 1, 1), torch.nan)}]):
        with pytest.raises(ValueError, match="finite"):
            calibrate_projector_mean(model, batches, 1)
        assert not bn._forward_pre_hooks
        assert torch.equal(bn.running_mean, torch.full((2,), 99.0))

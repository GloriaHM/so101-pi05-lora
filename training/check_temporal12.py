"""CPU checks for weighted flow loss, plus optional cloud LeRobot integration."""
import sys
import torch
from temporal12 import weighted_loss, install

x = torch.ones((2, 50, 6), requires_grad=True)
mask = torch.zeros((2, 50), dtype=torch.bool)
mask[1, 10:] = True
mask[0, :2] = True
assert weighted_loss(x).item() == 1
assert weighted_loss(x, mask).item() == 1
weighted_loss(x, mask).backward()
assert x.grad[0, 11, 0] == 2 * x.grad[0, 12, 0]
assert x.grad[mask].abs().sum() == 0
z = torch.zeros_like(x)
z[:, :12] = 1
torch.testing.assert_close(weighted_loss(z), torch.tensor(24 / 62))
torch.testing.assert_close(weighted_loss(z, mask, "none"), torch.tensor([20 / 58, 1.]))
assert weighted_loss(z, torch.ones_like(mask)).item() == 0
print("PASS: weight ratio, normalization, mask, gradients, per-sample reduction")
if "--lerobot" in sys.argv:
    from lerobot.policies.pi05 import modeling_pi05 as pi05
    policy = torch.nn.Linear(7554048, 1, bias=False, device="meta")
    original = pi05._reduce_training_rtc_loss
    install(policy)
    fn = pi05._reduce_training_rtc_loss
    torch.testing.assert_close(fn(z, mask, "mean"), torch.tensor(40 / 78))
    policy.eval()
    torch.testing.assert_close(fn(z, mask, "mean"), original(z, mask, "mean"))
    print("PASS: LeRobot training weighted, validation unchanged")

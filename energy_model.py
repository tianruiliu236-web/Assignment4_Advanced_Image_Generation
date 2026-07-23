import torch
import torch.nn as nn


class CifarEnergyModel(nn.Module):
    """CNN that assigns a scalar energy to a 32x32 RGB image."""
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1), nn.LeakyReLU(0.2),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.LeakyReLU(0.2),
            nn.AdaptiveAvgPool2d(1),
        )
        self.energy_head = nn.Linear(128, 1)

    def forward(self, images):
        return self.energy_head(self.features(images).flatten(1)).squeeze(1)


def langevin_sample(model, device, steps=30, step_size=0.03, batch_size=1):
    model.eval()
    images = torch.randn(batch_size, 3, 32, 32, device=device).clamp(-1, 1)
    for _ in range(steps):
        images.requires_grad_(True)
        gradient = torch.autograd.grad(model(images).sum(), images)[0]
        with torch.no_grad():
            images = (images - step_size * gradient + 0.005 * torch.randn_like(images)).clamp(-1, 1)
    return images.detach()

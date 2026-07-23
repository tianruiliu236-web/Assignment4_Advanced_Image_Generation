import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dimension=64):
        super().__init__()
        self.dimension = dimension

    def forward(self, timesteps):
        half = self.dimension // 2
        frequencies = torch.exp(-math.log(10000) * torch.arange(half, device=timesteps.device) / half)
        angles = timesteps.float().unsqueeze(1) * frequencies.unsqueeze(0)
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=1)


class TinyDenoiser(nn.Module):
    """Small time-conditioned CNN used to predict CIFAR-10 noise."""
    def __init__(self, time_dimension=64):
        super().__init__()
        self.time_embedding = nn.Sequential(SinusoidalTimeEmbedding(time_dimension), nn.Linear(time_dimension, 128), nn.SiLU(), nn.Linear(128, 64))
        self.down1 = nn.Conv2d(3, 64, 3, padding=1)
        self.down2 = nn.Conv2d(64, 128, 4, stride=2, padding=1)
        self.middle = nn.Conv2d(128, 128, 3, padding=1)
        self.up1 = nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1)
        self.output = nn.Conv2d(64, 3, 3, padding=1)

    def forward(self, x, timesteps):
        time = self.time_embedding(timesteps).unsqueeze(-1).unsqueeze(-1)
        x1 = F.silu(self.down1(x))
        x2 = F.silu(self.down2(x1))
        x2 = F.silu(self.middle(x2)) + torch.cat([time, time], dim=1)
        return self.output(F.silu(self.up1(x2)) + x1)


class DiffusionSampler:
    def __init__(self, timesteps=100, device="cpu"):
        self.timesteps, self.device = timesteps, device
        self.alphas = 1.0 - torch.linspace(1e-4, 0.02, timesteps, device=device)
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)

    def add_noise(self, images, timesteps, noise=None):
        noise = torch.randn_like(images) if noise is None else noise
        alpha_bar = self.alpha_bars[timesteps].view(-1, 1, 1, 1)
        return alpha_bar.sqrt() * images + (1 - alpha_bar).sqrt() * noise, noise

    @torch.no_grad()
    def sample(self, model, shape):
        image = torch.randn(shape, device=self.device)
        for step in reversed(range(self.timesteps)):
            time = torch.full((shape[0],), step, device=self.device, dtype=torch.long)
            alpha, alpha_bar = self.alphas[step], self.alpha_bars[step]
            image = (image - (1 - alpha) / (1 - alpha_bar).sqrt() * model(image, time)) / alpha.sqrt()
            if step > 0:
                image = image + (1 - alpha).sqrt() * torch.randn_like(image)
        return image.clamp(-1, 1)

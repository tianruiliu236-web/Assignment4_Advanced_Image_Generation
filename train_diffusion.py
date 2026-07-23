import os
import torch
import torch.nn.functional as F
from torch.optim import Adam
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.utils import save_image
from diffusion_model import TinyDenoiser, DiffusionSampler

device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
epochs, batch_size, subset_size = 3, 64, 5000
transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,) * 3, (0.5,) * 3)])
loader = DataLoader(Subset(datasets.CIFAR10("./data", train=True, download=True, transform=transform), range(subset_size)), batch_size=batch_size, shuffle=True)
model = TinyDenoiser().to(device)
optimizer = Adam(model.parameters(), lr=2e-4)
sampler = DiffusionSampler(timesteps=100, device=device)
os.makedirs("checkpoints", exist_ok=True); os.makedirs("samples", exist_ok=True)
for epoch in range(epochs):
    for images, _ in loader:
        images = images.to(device); times = torch.randint(0, sampler.timesteps, (images.size(0),), device=device)
        noisy, noise = sampler.add_noise(images, times); loss = F.mse_loss(model(noisy, times), noise)
        optimizer.zero_grad(); loss.backward(); optimizer.step()
    print(f"Epoch {epoch + 1}/{epochs} - diffusion loss: {loss.item():.4f}")
    save_image(sampler.sample(model, (16, 3, 32, 32)), f"samples/diffusion_epoch_{epoch + 1}.png", nrow=4, normalize=True)
torch.save(model.state_dict(), "checkpoints/cifar_diffusion.pth")
print("Saved checkpoints/cifar_diffusion.pth")

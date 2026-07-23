import os
import torch
from torch.optim import Adam
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.utils import save_image
from energy_model import CifarEnergyModel, langevin_sample

device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
epochs, batch_size, subset_size = 3, 64, 5000
transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,) * 3, (0.5,) * 3)])
loader = DataLoader(Subset(datasets.CIFAR10("./data", train=True, download=True, transform=transform), range(subset_size)), batch_size=batch_size, shuffle=True)
model, optimizer = CifarEnergyModel().to(device), None
optimizer = Adam(model.parameters(), lr=2e-4)
os.makedirs("checkpoints", exist_ok=True); os.makedirs("samples", exist_ok=True)
for epoch in range(epochs):
    for real_images, _ in loader:
        real_images = real_images.to(device)
        negative_images = langevin_sample(model, device, steps=10, batch_size=real_images.size(0))
        loss = model(real_images).mean() - model(negative_images).mean()
        optimizer.zero_grad(); loss.backward(); optimizer.step()
    print(f"Epoch {epoch + 1}/{epochs} - energy loss: {loss.item():.4f}")
    save_image(langevin_sample(model, device, steps=30, batch_size=16), f"samples/energy_epoch_{epoch + 1}.png", nrow=4, normalize=True)
torch.save(model.state_dict(), "checkpoints/cifar_energy.pth")
print("Saved checkpoints/cifar_energy.pth")

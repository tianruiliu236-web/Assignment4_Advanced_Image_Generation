from flask import Flask, jsonify
import torch
from torchvision import transforms
import base64
from io import BytesIO

from models import Generator
from diffusion_model import TinyDenoiser, DiffusionSampler
from energy_model import CifarEnergyModel, langevin_sample


app = Flask(__name__)

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

generator = Generator(noise_dim=100).to(device)
generator.load_state_dict(torch.load("checkpoints/gan_generator.pth", map_location=device))
generator.eval()


def load_checkpoint(model, checkpoint_name):
    checkpoint_path = f"checkpoints/{checkpoint_name}"
    try:
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        model.eval()
        return model
    except FileNotFoundError:
        return None


diffusion_model = load_checkpoint(TinyDenoiser().to(device), "cifar_diffusion.pth")
energy_model = load_checkpoint(CifarEnergyModel().to(device), "cifar_energy.pth")


@app.route("/")
def home():
    return jsonify({
        "message": "GAN API is running"
    })


@app.route("/generate-digit", methods=["GET"])
def generate_digit():
    with torch.no_grad():
        noise = torch.randn(1, 100).to(device)
        fake_image = generator(noise)

        fake_image = (fake_image + 1) / 2
        fake_image = fake_image.squeeze().cpu()

        image = transforms.ToPILImage()(fake_image)

        buffer = BytesIO()
        image.save(buffer, format="PNG")
        encoded_image = base64.b64encode(buffer.getvalue()).decode("utf-8")

    return jsonify({
        "message": "Generated handwritten digit image",
        "image_base64": encoded_image
    })


def encode_cifar_image(image_tensor):
    image_tensor = ((image_tensor.clamp(-1, 1) + 1) / 2).squeeze(0).cpu()
    image = transforms.ToPILImage()(image_tensor)
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


@app.route("/generate-cifar-diffusion", methods=["GET"])
def generate_cifar_diffusion():
    if diffusion_model is None:
        return jsonify({"error": "Train the diffusion model first: python train_diffusion.py"}), 503
    with torch.no_grad():
        sampler = DiffusionSampler(timesteps=100, device=device)
        fake_image = sampler.sample(diffusion_model, shape=(1, 3, 32, 32))
    return jsonify({"message": "Generated CIFAR-10 style image with the diffusion model", "image_base64": encode_cifar_image(fake_image)})


@app.route("/generate-cifar-energy", methods=["GET"])
def generate_cifar_energy():
    if energy_model is None:
        return jsonify({"error": "Train the energy model first: python train_energy.py"}), 503
    fake_image = langevin_sample(energy_model, device=device, steps=60)
    return jsonify({"message": "Generated CIFAR-10 style image with the energy-based model", "image_base64": encode_cifar_image(fake_image)})


if __name__ == "__main__":
    app.run(debug=True)

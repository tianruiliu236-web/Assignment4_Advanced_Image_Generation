# Assignment 4 Run Guide

## Install packages

```bash
pip install torch torchvision flask
```

## Train the models

Run the two scripts from this project folder. Each downloads CIFAR-10 the first time and saves a model checkpoint.

```bash
python train_diffusion.py
python train_energy.py
```

The short course version uses 5,000 CIFAR-10 training images and 3 epochs so it can run on a laptop. Increase `epochs` and `subset_size` for stronger image quality if time permits.

## Run the API

```bash
python app.py
```

Open these addresses in a browser:

- `http://127.0.0.1:5000/generate-digit`
- `http://127.0.0.1:5000/generate-cifar-diffusion`
- `http://127.0.0.1:5000/generate-cifar-energy`

The two CIFAR routes return JSON. Copy the `image_base64` value into an online base64 image viewer or use a small client script to save the returned PNG for screenshots.

## Suggested GitHub commit

```bash
git add app.py diffusion_model.py energy_model.py train_diffusion.py train_energy.py ASSIGNMENT4_ANSWERS.md README_ASSIGNMENT4.md
git commit -m "Add CIFAR diffusion and energy-based image generators"
git push
```

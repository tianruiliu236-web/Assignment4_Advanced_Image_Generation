# Assignment 4 - Advanced Image Generation

## Part 1 - Model deployment

This project extends the previous Flask GAN API with two CIFAR-10 image generators:

- `GET /generate-cifar-diffusion` generates a 32 x 32 RGB image by starting from Gaussian noise and repeatedly using a time-conditioned denoising network.
- `GET /generate-cifar-energy` generates a 32 x 32 RGB image with Langevin sampling. The sampler changes the input image in the direction that lowers the energy assigned by the energy model.

The diffusion model is trained with `train_diffusion.py`, and the energy model is trained with `train_energy.py`. Both scripts save a checkpoint in `checkpoints/`. The API returns a base64-encoded PNG, consistent with the prior `/generate-digit` endpoint.

## Part 2 - Building Blocks of a Diffusion Model

### Question 1

For an embedding dimension `d`, timestep `t`, and index `i = 0, ..., d/2 - 1`, the sinusoidal embedding is:

`embedding[2i] = sin(t / 10000^(2i/d))`

`embedding[2i + 1] = cos(t / 10000^(2i/d))`

The sine and cosine pair represents the same timestep at one frequency. Later pairs use lower frequencies, so the embedding contains both fast and slow changes with time.

### Question 2

With `d = 8`, `t = 1`, and maximum period 10000, the vector is approximately:

`[sin(1), cos(1), sin(0.1), cos(0.1), sin(0.01), cos(0.01), sin(0.001), cos(0.001)]`

`= [0.841471, 0.540302, 0.099833, 0.995004, 0.010000, 0.999950, 0.001000, 1.000000]`

### Question 3

Both transformer positional encoding and diffusion time embeddings use sine and cosine functions at different frequencies. This provides a fixed-size representation that can represent positions or timesteps beyond the training examples. The key difference is the information they represent and where they are used. Transformers add positional encoding to token embeddings so attention knows token order. Diffusion models give the time embedding to the denoising network so it knows the current noise level and which reverse-diffusion step it is performing.

### Question 4

Each stride-2 block halves the height and width:

`64 x 64 -> 32 x 32 -> 16 x 16 -> 8 x 8`

The bottleneck spatial resolution is `8 x 8`.

### Question 5

Given the noisy image `x_t` and timestep `t`, the UNet predicts the noise `epsilon_theta(x_t, t)` that was added to the original image. During training, this prediction is compared with the actual sampled noise `epsilon`, usually with mean squared error:

`L = ||epsilon - epsilon_theta(x_t, t)||^2`

Minimizing this loss teaches the model to remove noise at every timestep. During sampling, the predicted noise is used to move from `x_t` toward a less noisy image `x_(t-1)`.

## Part 3 - Building Blocks of an Energy Model

### Question 6

**a)** For `y = x^2 + 3x`, `dy/dx = 2x + 3`. At `x = 2`, the expected gradient is `7`. Therefore the code prints `x.grad = tensor([7.])`.

**b)** With `requires_grad=False`, PyTorch does not build the gradient graph from `x`. Calling `backward()` on this expression raises an error because there is no tensor in the computation that requires gradients.

**c)** No. `torch.tensor(...)` uses `requires_grad=False` by default, so gradients are not tracked unless the flag is explicitly set to `True`.

### Question 7

**a)** `w.grad` is `None` because `w` was created without `requires_grad=True`. PyTorch therefore tracks gradients for `x`, but not for `w`.

**b)** Change the weights to:

```python
w = torch.tensor([1.0, 3.0], requires_grad=True)
```

Then `y.backward()` gives `w.grad = tensor([4., 2.])`, because the partial derivatives are `dy/dw[0] = x^2 = 4` and `dy/dw[1] = x = 2`.

**c)** No. As in Question 6, tensors do not track gradients by default.

### Question 8

`detach()` removes `z` from the computational graph. Therefore `w` does not require gradients and `w.backward()` fails. To still use `z` while preserving the graph, make `z` a clone instead of a detached tensor:

```python
x = torch.tensor([1.0], requires_grad=True)
y = x * 3
z = y.clone()
w = z * 2
w.backward()
print(x.grad)  # tensor([6.])
```

### Question 9

Gradients accumulate in the `.grad` attribute. The first backward call adds `2` to `x.grad`; the second adds `3`, so it prints `5` rather than replacing the first gradient. Before each independent backward pass, clear the accumulated gradient:

```python
x.grad.zero_()
```

For model training, the equivalent standard practice is `optimizer.zero_grad()` before calling `loss.backward()`.

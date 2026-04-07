import numpy as np
import torch


def DataTransform(sample, config):
    """
    Returns a weakly augmented view and a strongly augmented view of the input.

    Weak augmentation: mild Gaussian noise only, preserving the overall temporal
        structure and signal amplitude of the original data.
    Strong augmentation: five sequential transformations -- Gaussian noise injection,
        temporal cropping, time warping, amplitude scaling, and random masking --
        designed to maximally diversify the view while retaining terrain-discriminative
        invariance.
    """
    weak_aug = _weak_augment(sample, config)
    strong_aug = _strong_augment(sample, config)
    return weak_aug, strong_aug


# ---------------------------------------------------------------------------
# Public augmentation primitives (also used by ablation / comparison scripts)
# ---------------------------------------------------------------------------

def jitter(x, sigma=0.5):
    """Add zero-mean Gaussian noise with standard deviation *sigma*."""
    x_np = x.cpu().numpy() if torch.is_tensor(x) else np.array(x, dtype=np.float32)
    noisy = x_np + np.random.normal(loc=0.0, scale=sigma, size=x_np.shape)
    return torch.from_numpy(noisy.astype(np.float32))


def temporal_crop(x, crop_ratio=0.3):
    """Zero out a randomly positioned contiguous segment of length crop_ratio * T.

    After Z-score normalisation the signal has unit variance, so setting cropped
    positions to 0 (the mean) is equivalent to masking out the local context.
    """
    x_np = x.cpu().numpy() if torch.is_tensor(x) else np.array(x, dtype=np.float32)
    result = x_np.copy()
    T = x_np.shape[2]
    crop_len = max(1, int(T * crop_ratio))
    for i in range(x_np.shape[0]):
        start = np.random.randint(0, T - crop_len + 1)
        result[i, :, start:start + crop_len] = 0.0
    return torch.from_numpy(result.astype(np.float32))


def time_warp(x, sigma=0.2, knot=4):
    """Smoothly warp the time axis via piecewise-linear random displacement.

    *knot* interior control points receive displacements sampled from
    N(0, sigma * T); endpoints are fixed so the output length is unchanged.
    Monotonicity is enforced by cumulative lower-bound clipping so that
    np.interp can safely resample each channel.
    """
    x_np = x.cpu().numpy() if torch.is_tensor(x) else np.array(x, dtype=np.float32)
    T = x_np.shape[2]
    orig_steps = np.arange(T, dtype=np.float32)
    result = np.zeros_like(x_np, dtype=np.float32)

    for i in range(x_np.shape[0]):
        # Build knot schedule; displace only interior knots
        knot_t = np.linspace(0, T - 1, knot + 2)
        disp = np.zeros(knot + 2)
        disp[1:-1] = np.random.normal(0.0, sigma * T, knot)
        warp_vals = np.clip(knot_t + disp, 0.0, T - 1.0)
        # Enforce strict monotonicity
        for j in range(1, len(warp_vals)):
            warp_vals[j] = max(warp_vals[j], warp_vals[j - 1] + 0.01)
        warp_vals = np.clip(warp_vals, 0.0, T - 1.0)
        # Interpolate warp path at every time step
        warp_path = np.interp(orig_steps, knot_t, warp_vals)
        # Resample each channel at the warped positions
        for c in range(x_np.shape[1]):
            result[i, c] = np.interp(warp_path, orig_steps, x_np[i, c])

    return torch.from_numpy(result)


def amplitude_scale(x, sigma=0.1):
    """Multiply each sample by a scalar drawn from N(1.0, sigma), clipped to [0.5, 1.5]."""
    x_np = x.cpu().numpy() if torch.is_tensor(x) else np.array(x, dtype=np.float32)
    factor = np.random.normal(1.0, sigma, size=(x_np.shape[0], 1, 1))
    factor = np.clip(factor, 0.5, 1.5)
    return torch.from_numpy((x_np * factor).astype(np.float32))


def random_mask(x, mask_ratio=0.15):
    """Zero out a randomly positioned contiguous block of length mask_ratio * T."""
    x_np = x.cpu().numpy() if torch.is_tensor(x) else np.array(x, dtype=np.float32)
    result = x_np.copy()
    T = x_np.shape[2]
    mask_len = max(1, int(T * mask_ratio))
    for i in range(x_np.shape[0]):
        start = np.random.randint(0, T - mask_len + 1)
        result[i, :, start:start + mask_len] = 0.0
    return torch.from_numpy(result.astype(np.float32))


# ---------------------------------------------------------------------------
# Internal pipeline helpers
# ---------------------------------------------------------------------------

def _weak_augment(x, config):
    """Weak view: only mild Gaussian noise (sigma = jitter_weak_sigma)."""
    return jitter(x, sigma=config.augmentation.jitter_weak_sigma)


def _strong_augment(x, config):
    """Strong view: five-operation sequential pipeline."""
    x = jitter(x,          sigma=config.augmentation.jitter_sigma)
    x = temporal_crop(x,   crop_ratio=config.augmentation.crop_ratio)
    x = time_warp(x,       sigma=config.augmentation.warp_sigma)
    x = amplitude_scale(x, sigma=config.augmentation.scale_sigma)
    x = random_mask(x,     mask_ratio=config.augmentation.mask_ratio)
    return x

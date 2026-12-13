"""Class-conditional DDPM built on top of denoising-diffusion-pytorch.

Classes:
    ClassCondUnet            – Unet subclass that adds class embedding to time emb.
    ClassCondGaussianDiffusion – GaussianDiffusion subclass that threads class labels
                                through training loss and DDIM / DDPM sampling with
                                classifier-free guidance (CFG).

Usage:
    unet = ClassCondUnet(num_classes=10, cond_drop_prob=0.1,
                         dim=64, dim_mults=(1, 2, 4, 8))
    diffusion = ClassCondGaussianDiffusion(unet, image_size=32,
                                           timesteps=1000, sampling_timesteps=250)

    # Training
    loss = diffusion(imgs, classes=labels)   # imgs in [0,1]

    # Inference (DDIM + CFG)
    samples = diffusion.sample(classes=torch.tensor([0,1,2]),
                               cond_scale=3.0)  # [0,1] output
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from functools import partial
from tqdm import tqdm

from denoising_diffusion_pytorch import Unet, GaussianDiffusion
from denoising_diffusion_pytorch.denoising_diffusion_pytorch import (
    ModelPrediction,
    extract,
    identity,
    default,
)
from einops import reduce


class ClassCondUnet(Unet):
    """Unet with class conditioning.

    A class embedding of the same dimensionality as the time embedding is added
    to the time-step embedding *after* time_mlp.  During training, class labels
    are randomly dropped with probability ``cond_drop_prob`` (replaced by the
    null-class index = num_classes) to enable classifier-free guidance.
    """

    def __init__(self, num_classes: int, cond_drop_prob: float = 0.1, **kwargs):
        super().__init__(**kwargs)
        self.num_classes = num_classes
        self.cond_drop_prob = cond_drop_prob
        self.null_class_idx = num_classes          # reserved index for "no class"
        time_dim = kwargs.get("dim", 64) * 4
        # +1 slot for the null class
        self.class_emb = nn.Embedding(num_classes + 1, time_dim)
        nn.init.normal_(self.class_emb.weight, std=0.02)

    def forward(self, x, time, x_self_cond=None, classes=None):
        if self.self_condition:
            x_self_cond = default(x_self_cond, lambda: torch.zeros_like(x))
            x = torch.cat((x_self_cond, x), dim=1)

        x = self.init_conv(x)
        r = x.clone()

        t = self.time_mlp(time)

        if classes is not None:
            if self.training and self.cond_drop_prob > 0.0:
                keep = torch.rand(len(classes), device=classes.device) > self.cond_drop_prob
                classes = torch.where(
                    keep, classes,
                    classes.new_full(classes.shape, self.null_class_idx)
                )
            t = t + self.class_emb(classes)

        h = []
        for block1, block2, attn, downsample in self.downs:
            x = block1(x, t)
            h.append(x)
            x = block2(x, t)
            x = attn(x) + x
            h.append(x)
            x = downsample(x)

        x = self.mid_block1(x, t)
        x = self.mid_attn(x) + x
        x = self.mid_block2(x, t)

        for block1, block2, attn, upsample in self.ups:
            x = torch.cat((x, h.pop()), dim=1)
            x = block1(x, t)
            x = torch.cat((x, h.pop()), dim=1)
            x = block2(x, t)
            x = attn(x) + x
            x = upsample(x)

        x = torch.cat((x, r), dim=1)
        x = self.final_res_block(x, t)
        return self.final_conv(x)


class ClassCondGaussianDiffusion(GaussianDiffusion):
    """GaussianDiffusion extended for class-conditional generation + CFG.

    Only three internal methods are overridden:
        model_predictions – injects class labels; runs two forward passes for CFG
        p_losses          – passes class labels to the model during training
        forward           – accepts ``classes`` kwarg and forwards to p_losses

    The sampling pipeline (p_sample / p_sample_loop / ddim_sample / sample) is
    re-implemented to propagate ``classes`` and ``cond_scale`` through every step.
    """

    # ── training ──────────────────────────────────────────────────────────────

    def model_predictions(self, x, t, x_self_cond=None, classes=None,
                          cond_scale=1.0, clip_x_start=False,
                          rederive_pred_noise=False):
        if cond_scale == 1.0 or classes is None:
            model_output = self.model(x, t, x_self_cond, classes=classes)
        else:
            # Classifier-free guidance: blend conditioned & unconditioned outputs
            null_cls = classes.new_full(classes.shape, self.model.null_class_idx)
            cond_out = self.model(x, t, x_self_cond, classes=classes)
            uncond_out = self.model(x, t, x_self_cond, classes=null_cls)
            model_output = uncond_out + cond_scale * (cond_out - uncond_out)

        maybe_clip = partial(torch.clamp, min=-1.0, max=1.0) if clip_x_start else identity

        if self.objective == "pred_noise":
            pred_noise = model_output
            x_start = self.predict_start_from_noise(x, t, pred_noise)
            x_start = maybe_clip(x_start)
            if clip_x_start and rederive_pred_noise:
                pred_noise = self.predict_noise_from_start(x, t, x_start)
        elif self.objective == "pred_x0":
            x_start = maybe_clip(model_output)
            pred_noise = self.predict_noise_from_start(x, t, x_start)
        elif self.objective == "pred_v":
            v = model_output
            x_start = self.predict_start_from_v(x, t, v)
            x_start = maybe_clip(x_start)
            pred_noise = self.predict_noise_from_start(x, t, x_start)
        else:
            raise ValueError(f"unknown objective {self.objective}")

        return ModelPrediction(pred_noise, x_start)

    def p_losses(self, x_start, t, noise=None, classes=None,
                 offset_noise_strength=None):
        from random import random

        b, c, h, w = x_start.shape
        noise = default(noise, lambda: torch.randn_like(x_start))

        offset_noise_strength = default(offset_noise_strength,
                                        self.offset_noise_strength)
        if offset_noise_strength > 0.0:
            from einops import rearrange
            offset_noise = torch.randn(x_start.shape[:2], device=self.device)
            noise = noise + offset_noise_strength * rearrange(offset_noise, "b c -> b c 1 1")

        x = self.q_sample(x_start=x_start, t=t, noise=noise)

        x_self_cond = None
        if self.self_condition and random() < 0.5:
            with torch.no_grad():
                x_self_cond = self.model_predictions(x, t, classes=classes).pred_x_start
                x_self_cond.detach_()

        model_out = self.model(x, t, x_self_cond, classes=classes)

        if self.objective == "pred_noise":
            target = noise
        elif self.objective == "pred_x0":
            target = x_start
        elif self.objective == "pred_v":
            target = self.predict_v(x_start, t, noise)
        else:
            raise ValueError(f"unknown objective {self.objective}")

        loss = F.mse_loss(model_out, target, reduction="none")
        loss = reduce(loss, "b ... -> b", "mean")
        loss = loss * extract(self.loss_weight, t, loss.shape)
        return loss.mean()

    def forward(self, img, classes=None, *args, **kwargs):
        b, c, h, w, device, img_size = *img.shape, img.device, self.image_size
        assert h == img_size[0] and w == img_size[1], (
            f"image must be {img_size}, got {(h, w)}"
        )
        t = torch.randint(0, self.num_timesteps, (b,), device=device).long()
        img = self.normalize(img)
        return self.p_losses(img, t, classes=classes, *args, **kwargs)

    # ── sampling ──────────────────────────────────────────────────────────────

    @torch.inference_mode()
    def p_sample(self, x, t: int, x_self_cond=None, classes=None, cond_scale=1.0):
        b, *_, device = *x.shape, self.device
        batched_times = torch.full((b,), t, device=device, dtype=torch.long)
        preds = self.model_predictions(
            x, batched_times, x_self_cond,
            classes=classes, cond_scale=cond_scale,
        )
        x_start = preds.pred_x_start.clamp(-1.0, 1.0)
        model_mean, _, posterior_log_var = self.q_posterior(
            x_start=x_start, x_t=x, t=batched_times
        )
        noise = torch.randn_like(x) if t > 0 else 0.0
        return model_mean + (0.5 * posterior_log_var).exp() * noise, x_start

    @torch.inference_mode()
    def p_sample_loop(self, shape, classes=None, cond_scale=1.0,
                      return_all_timesteps=False):
        device = self.device
        img = torch.randn(shape, device=device)
        imgs = [img]
        x_start = None
        for t in tqdm(reversed(range(self.num_timesteps)),
                      desc="DDPM sampling", total=self.num_timesteps, leave=False):
            self_cond = x_start if self.self_condition else None
            img, x_start = self.p_sample(img, t, self_cond,
                                         classes=classes, cond_scale=cond_scale)
            imgs.append(img)
        ret = img if not return_all_timesteps else torch.stack(imgs, dim=1)
        return self.unnormalize(ret)

    @torch.inference_mode()
    def ddim_sample(self, shape, classes=None, cond_scale=1.0,
                    return_all_timesteps=False):
        batch, device = shape[0], self.device
        total_timesteps = self.num_timesteps
        sampling_timesteps = self.sampling_timesteps
        eta = self.ddim_sampling_eta

        times = torch.linspace(-1, total_timesteps - 1, steps=sampling_timesteps + 1)
        times = list(reversed(times.int().tolist()))
        time_pairs = list(zip(times[:-1], times[1:]))

        img = torch.randn(shape, device=device)
        imgs = [img]
        x_start = None

        for time, time_next in tqdm(time_pairs, desc="DDIM sampling", leave=False):
            time_cond = torch.full((batch,), time, device=device, dtype=torch.long)
            self_cond = x_start if self.self_condition else None
            pred_noise, x_start, *_ = self.model_predictions(
                img, time_cond, self_cond,
                classes=classes, cond_scale=cond_scale,
                clip_x_start=True, rederive_pred_noise=True,
            )
            if time_next < 0:
                img = x_start
                imgs.append(img)
                continue

            alpha = self.alphas_cumprod[time]
            alpha_next = self.alphas_cumprod[time_next]
            sigma = eta * ((1 - alpha / alpha_next) * (1 - alpha_next) / (1 - alpha)).sqrt()
            c = (1 - alpha_next - sigma ** 2).sqrt()
            img = (x_start * alpha_next.sqrt()
                   + c * pred_noise
                   + sigma * torch.randn_like(img))
            imgs.append(img)

        ret = img if not return_all_timesteps else torch.stack(imgs, dim=1)
        return self.unnormalize(ret)

    @torch.inference_mode()
    def sample(self, classes: torch.Tensor, cond_scale: float = 3.0,
               return_all_timesteps: bool = False) -> torch.Tensor:
        """Generate images conditioned on ``classes``.

        Args:
            classes: LongTensor of shape (N,) with class indices 0..num_classes-1.
            cond_scale: classifier-free guidance scale (1.0 = no guidance).

        Returns:
            Tensor of shape (N, C, H, W) in [0, 1].
        """
        (h, w), channels = self.image_size, self.channels
        batch_size = len(classes)
        sample_fn = self.p_sample_loop if not self.is_ddim_sampling else self.ddim_sample
        return sample_fn(
            (batch_size, channels, h, w),
            classes=classes,
            cond_scale=cond_scale,
            return_all_timesteps=return_all_timesteps,
        )

"""
Training loops implementing Algorithm 1 faithfully.

THE KEY FIX over the original release
-------------------------------------
The original `train_diffusion` (a) was called without the autoencoder, so the
quantum alignment auxiliary was *never* computed, and (b) when it was computed
it did `ae(ae.decode(pred_z0))`, an encode-decode round trip that does not
correspond to anything in Algorithm 1. As a result the published code did not
implement the paper's regularization mechanism at all.

Here:
  * The AE is a real VAE (recon + KL), Algorithm 1 lines 3-5, 14-15.
  * Diffusion is trained on the *regularized* latent ztilde0 = M(Phi_reg(Q(z0))),
    Algorithm 1 line 6-9, which is how the quantum noise shapes the learned
    denoiser (the indirect-during-training mechanism, jsTj-W3).
  * The alignment auxiliary L_align = || M(rho_t(theta)) - z_t ||^2 is computed
    by re-regularizing the predicted clean latent through the *same* quantum
    block (Algorithm 1 lines 10-12), with weight lambda_q.
  * Optional monotonicity penalty (Appendix B.1) and spectral-norm enforcement
    support the conditional Theorem 4.8 (xHCx-W1).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from tqdm import tqdm

from .diffusion import make_schedule, extract
from .ema import EMA


# --------------------------------------------------------------------------- #
def train_autoencoder(ae, train_loader, config, device, logger=None):
    ae.to(device).train()
    opt = torch.optim.Adam(ae.parameters(), lr=config["ae_lr"],
                           weight_decay=config.get("weight_decay", 0.0))
    lambda_kl = config.get("lambda_kl", 1e-4)
    use_amp = config.get("amp", True) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    for epoch in range(config["ae_epochs"]):
        run_recon = run_kl = 0.0
        pbar = tqdm(train_loader, desc=f"[AE] epoch {epoch+1}/{config['ae_epochs']}",
                    disable=config.get("quiet", False))
        for images, _ in pbar:
            images = images.to(device)
            opt.zero_grad()
            with torch.amp.autocast("cuda", enabled=use_amp):
                xhat, ztilde0, z0, mu, logvar = ae(images)
                recon = F.mse_loss(xhat, images)
                kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
                loss = recon + lambda_kl * kl
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(ae.parameters(), config.get("grad_clip", 5.0))
            scaler.step(opt)
            scaler.update()
            run_recon += recon.item(); run_kl += kl.item()
            pbar.set_postfix(recon=f"{recon.item():.4f}", kl=f"{kl.item():.3f}")
        if logger:
            logger.log({"ae/recon": run_recon / len(train_loader),
                        "ae/kl": run_kl / len(train_loader), "ae/epoch": epoch})
    return ae


# --------------------------------------------------------------------------- #
@torch.no_grad()
def build_regularized_latents(ae, train_loader, device):
    """Extract ztilde0 = M(Phi_reg(Q(z0))) for the whole training set.

    Diffusion is trained on these regularized latents -- this is the channel
    through which quantum noise reshapes the denoiser (jsTj-W3)."""
    ae.eval()
    zs = []
    for images, _ in tqdm(train_loader, desc="[latents] extracting", leave=False):
        images = images.to(device)
        ztilde0, _, _, _ = ae.encode_regularized(images, sample=False)
        zs.append(ztilde0.cpu())
    return torch.cat(zs, 0)


# --------------------------------------------------------------------------- #
def train_diffusion(denoiser, z_train, config, device, ae=None, logger=None):
    denoiser.to(device).train()
    if ae is not None:
        ae.to(device).eval()
    opt = torch.optim.AdamW(denoiser.parameters(), lr=config["diff_lr"],
                            weight_decay=config.get("diff_weight_decay", 0.0))
    use_amp = config.get("amp", True) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    lambda_q = config.get("lambda_q", 0.1)
    mono_pen = config.get("mono_penalty", 0.0)
    mono_mu = config.get("mono_mu", 0.05)
    T = config["timesteps"]
    sch = make_schedule(T, config.get("schedule_kind", "cosine"),
                        config.get("schedule_scale", 1.0), device)

    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(z_train),
        batch_size=config["diff_batch_size"], shuffle=True,
        num_workers=config.get("num_workers", 2), pin_memory=True)

    ema = EMA(denoiser, config.get("ema_decay", 0.999)) if config.get("use_ema", True) else None

    for epoch in range(config["diff_epochs"]):
        run_score = run_align = run_mono = 0.0
        pbar = tqdm(loader, desc=f"[diff] epoch {epoch+1}/{config['diff_epochs']}",
                    disable=config.get("quiet", False))
        for (z0_batch,) in pbar:
            ztilde0 = z0_batch.to(device)
            B = ztilde0.shape[0]
            t = torch.randint(0, T, (B,), device=device)
            noise = torch.randn_like(ztilde0)
            sa = extract(sch["sqrt_acp"], t, ztilde0.shape)
            s1m = extract(sch["sqrt_1m_acp"], t, ztilde0.shape)
            z_t = sa * ztilde0 + s1m * noise

            opt.zero_grad()
            with torch.amp.autocast("cuda", enabled=use_amp):
                eps_pred = denoiser(z_t, t)
                score_loss = F.mse_loss(eps_pred, noise)      # eps-prediction

                align_loss = torch.zeros((), device=device)
                if ae is not None and lambda_q > 0:
                    # predicted clean latent from eps
                    pred_z0 = (z_t - s1m * eps_pred) / sa.clamp_min(1e-4)
                    # re-regularize through the SAME quantum block:
                    # M(rho_t(theta)) target == ae.regularize(pred_z0).
                    # gradient flows into the denoiser; quantum block frozen.
                    with torch.no_grad():
                        m_rho = ae.regularize(pred_z0.float())
                    align_loss = F.mse_loss(pred_z0, m_rho)

                mono_loss = torch.zeros((), device=device)
                if mono_pen > 0:
                    zp = z_t[torch.randperm(B, device=device)]
                    ds = denoiser(z_t, t) - denoiser(zp, t)
                    dzz = z_t - zp
                    inner = (ds * dzz).sum(-1)
                    sq = dzz.pow(2).sum(-1)
                    mono_loss = torch.relu(mono_mu * sq - inner).mean()

                loss = score_loss + lambda_q * align_loss + mono_pen * mono_loss

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(denoiser.parameters(),
                                           config.get("grad_clip", 5.0))
            scaler.step(opt)
            scaler.update()
            if ema is not None:
                ema.update(denoiser)
            run_score += score_loss.item()
            run_align += float(align_loss.detach())
            run_mono += float(mono_loss)
            pbar.set_postfix(score=f"{score_loss.item():.4f}",
                             align=f"{float(align_loss):.4f}")
        if logger:
            logger.log({"diff/score": run_score / len(loader),
                        "diff/align": run_align / len(loader),
                        "diff/mono": run_mono / len(loader), "diff/epoch": epoch})
    return denoiser, ema

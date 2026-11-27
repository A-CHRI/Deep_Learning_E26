import torch
import torch.nn.functional as F


def kl_divergence(mu, logvar):
    return -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=-1).mean()


def compute_vae_loss(outputs, bias_labels, beta=0.1, lambda_style=1.0, lambda_adv=1.0):
    loss_recon = outputs["recon_loss"]
    
    loss_kl = (
        kl_divergence(outputs["mu_c"], outputs["logvar_c"]) +
        kl_divergence(outputs["mu_s"], outputs["logvar_s"])
    )
    
    loss_style = F.cross_entropy(outputs["style_logits"], bias_labels)
    loss_adv = F.cross_entropy(outputs["adv_logits"], bias_labels)

    total_loss = (
        loss_recon
        + (beta * loss_kl)
        + (lambda_style * loss_style)
        + (lambda_adv * loss_adv)
    )

    metrics = {
        "total": total_loss.item(),
        "recon": loss_recon.item(),
        "kl": loss_kl.item(),
        "style": loss_style.item(),
        "adv": loss_adv.item(),
    }
    return total_loss, metrics
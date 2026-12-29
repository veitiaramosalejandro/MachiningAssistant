"""State classifier using the existing LSTM-VAE encoder.

The default three-class head preserves the existing MSM checkpoint layout.
Other tasks supply their class count and retain their own label-name mapping.
"""

import torch
from torch import nn
from torch.nn import functional as F

from model import ModelConfig, VAE


class StateClassifier(nn.Module):
    """Classify posterior means and optionally reconstruct the input window."""

    def __init__(
        self,
        config: ModelConfig,
        num_classes: int = 3,
        *,
        context_dim: int = 0,
        context_embedding_dim: int = 0,
        predict_overrides: bool = False,
    ):
        super().__init__()
        if not isinstance(num_classes, int) or isinstance(num_classes, bool) or num_classes < 2:
            raise ValueError("num_classes must be an integer of at least two")
        self.config = config
        self.num_classes = num_classes
        if not isinstance(context_dim, int) or isinstance(context_dim, bool) or context_dim < 0:
            raise ValueError("context_dim must be a nonnegative integer")
        if not isinstance(context_embedding_dim, int) or isinstance(context_embedding_dim, bool) or context_embedding_dim < 0:
            raise ValueError("context_embedding_dim must be a nonnegative integer")
        if context_embedding_dim and not context_dim:
            raise ValueError("context_embedding_dim requires context_dim")
        self.context_dim = context_dim
        self.context_embedding_dim = context_embedding_dim
        self.predict_overrides = bool(predict_overrides)
        self.vae = VAE(config)
        feature_dim = config.latent_dim + (context_embedding_dim or context_dim)
        self.head = nn.Sequential(
            nn.Linear(feature_dim, 32),
            nn.GELU(),
            nn.Linear(32, num_classes),
        )
        self.override_head = (
            nn.Sequential(nn.Linear(feature_dim, 32), nn.GELU(), nn.Linear(32, 2))
            if self.predict_overrides else None
        )
        self.context_encoder = (
            nn.Linear(context_dim, context_embedding_dim)
            if context_embedding_dim else None
        )

    @property
    def quality_head(self) -> nn.Module:
        """Return the default quality classifier without registering it twice."""
        return self.head

    def forward(
        self, x: torch.Tensor, reconstruct: bool = True, *, context: torch.Tensor | None = None,
        quality_head: nn.Module | None = None,
    ) -> dict[str, torch.Tensor]:
        if reconstruct:
            output = self.vae(x)
        else:
            mu, logvar = self.vae.encode(x)
            output = {"mu": mu, "logvar": logvar, "z": mu}
        features = output["mu"]
        if self.context_dim:
            if context is None:
                raise ValueError("context is required")
            if tuple(context.shape) != (x.shape[0], self.context_dim):
                raise ValueError(f"Expected context shape ({x.shape[0]}, {self.context_dim})")
            if context.dtype != torch.float32:
                raise TypeError("context must be a float32 tensor")
            if not torch.isfinite(context).all():
                raise ValueError("context must contain only finite values")
            context_embedding = (
                self.context_encoder(context) if self.context_encoder is not None else context
            )
            features = torch.cat((features, context_embedding), dim=-1)
            output["context_embedding"] = context_embedding
        elif context is not None:
            raise ValueError("This classifier was built for waveform input only")
        head = self.quality_head if quality_head is None else quality_head
        output["logits"] = head(features)
        if self.override_head is not None:
            output["override_percent"] = 150.0 * torch.sigmoid(self.override_head(features))
        return output


def classification_loss(
    output: dict[str, torch.Tensor],
    target: torch.Tensor,
    x: torch.Tensor | None = None,
    reconstruction_weight: float = 0.05,
    beta: float = 0.001,
    class_weights: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """CE + reconstruction_weight * mean MSE + beta * batch-mean latent KL.

Reconstruction is optional. If it was requested by the forward pass and has
a nonzero loss weight, its target waveform must be supplied as ``x``.
"""
    ce_loss = F.cross_entropy(output["logits"], target, weight=class_weights)
    reconstruction_loss = ce_loss.new_zeros(())
    if "reconstruction" in output:
        if x is None:
            if reconstruction_weight != 0:
                raise ValueError("Provide x to compute the reconstruction loss, or use reconstruct=False")
        else:
            reconstruction_loss = F.mse_loss(output["reconstruction"], x)
    mu, logvar = output["mu"], output["logvar"]
    kl_loss = (-0.5 * (1 + logvar - mu.square() - logvar.exp()).sum(dim=-1)).mean()
    return {
        "loss": ce_loss + reconstruction_weight * reconstruction_loss + beta * kl_loss,
        "ce_loss": ce_loss,
        "reconstruction_loss": reconstruction_loss,
        "kl_loss": kl_loss,
    }

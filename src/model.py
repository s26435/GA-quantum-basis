import math

import torch
import torch.distributions as D
from torch import nn


def _sample_normal(mu, log_std):
    log_std = log_std.clamp(-5.0, 2.0)
    std = torch.exp(log_std)
    x = mu + torch.randn_like(std) * std
    # Hold the sample fixed when differentiating its log probability (REINFORCE).
    logp = -0.5 * (((x.detach() - mu) / std) ** 2 + 2.0 * log_std + math.log(2.0 * math.pi))
    return x, logp.sum(dim=1), log_std


class PopGenerator(nn.Module):
    def __init__(self, population_size: int, genome_size: int, zdim: int, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.zdim = zdim
        self.gen_size = genome_size
        self.pop_size = population_size

        self.net = nn.Sequential(
            nn.Linear(zdim, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 2 * genome_size),
        )

        self.mask_encoder = nn.Sequential(
            nn.Linear(zdim, 64),
            nn.LeakyReLU(0.2),
            nn.Linear(64, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, genome_size),
        )

    def sample(
        self, z: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.net(z)
        mu, log_std = out.chunk(2, dim=1)
        x, logp, log_std = _sample_normal(mu, log_std)

        logits = self.mask_encoder(z)
        probs = torch.sigmoid(logits)
        distribution = D.Bernoulli(probs=probs)
        sampled_mask = distribution.sample()
        mask_logp = distribution.log_prob(sampled_mask).sum(dim=1)

        # Straight-through estimator for the discrete mask.
        mask = sampled_mask + probs - probs.detach()

        return x, logp + mask_logp, log_std, mask

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x, _, _, m = self.sample(z)
        return x, m


class GaussianPolicy(nn.Module):
    def __init__(self, pop_size: int, zdim: int):
        super().__init__()
        self.mu = nn.Parameter(torch.zeros(pop_size, zdim))
        self.log_std = nn.Parameter(torch.zeros(pop_size, zdim))

    def sample(self) -> tuple[torch.Tensor, torch.Tensor]:
        x, logp, _ = _sample_normal(self.mu, self.log_std)
        return x, logp

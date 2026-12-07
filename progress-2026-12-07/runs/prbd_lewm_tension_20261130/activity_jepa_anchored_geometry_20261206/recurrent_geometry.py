"""Observation-anchored field conditioned on an accepted-innovation state.

The module contains no host or training-data logic.  A caller must commit only
real observations and must not write private candidate predictions as facts.
"""
import math

import torch
import torch.nn.functional as F
from torch import nn


class RecurrentGeometry(nn.Module):
    def __init__(self, dim=192, rank=8, hidden_dim=64, retention=0.8):
        super().__init__()
        if dim < 1 or rank < 1 or hidden_dim < 1:
            raise ValueError("dim, rank and hidden_dim must be positive")
        if not 0 <= retention <= 1:
            raise ValueError("retention must lie in [0, 1]")
        self.dim = dim
        self.rank = rank
        self.retention = retention
        self.field = nn.Sequential(
            nn.Linear(3 * dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim * rank),
        )

    def basis(self, state, goal, work):
        """Independently normalize each input; zero work contributes zeros.

        Layer norm's epsilon is PyTorch's numerical default.  The non-affine
        form keeps an exactly zero work input zero, with no learned offset.
        """
        norm = lambda x: F.layer_norm(x, (self.dim,))
        inputs = torch.cat((norm(state), norm(goal), norm(work)), dim=-1)
        return self.field(inputs).unflatten(-1, (self.dim, self.rank)) / math.sqrt(self.dim)

    def correction(self, prior, observed, goal, work):
        """Return K(s-p), with K formed before this observation arrives."""
        basis = self.basis(prior, goal, work)
        transpose = basis.transpose(-2, -1)
        eye = torch.eye(self.rank, device=prior.device, dtype=prior.dtype)
        rhs = transpose @ (observed - prior).unsqueeze(-1)
        return (basis @ torch.linalg.solve(eye + transpose @ basis, rhs)).squeeze(-1)

    def receive(self, prior, observed, goal, work):
        """Return (real committed state, next work, filtered innovation)."""
        filtered = self.correction(prior, observed, goal, work)
        committed = observed - filtered
        accepted = committed - prior
        next_work = self.retention * work + (1 - self.retention) * accepted
        return committed, next_work, filtered

    def potential(self, predicted, goal, work):
        """Evaluate the same field around the true goal; no goal shift."""
        difference = predicted - goal
        basis = self.basis(predicted, goal, work)
        directional = basis.transpose(-2, -1) @ difference.unsqueeze(-1)
        return 0.5 * (difference.square().sum(-1) + directional.square().sum((-2, -1)))

    def cost(self, predictions, goal, work):
        """Score all candidate steps while treating the passed work as read-only."""
        expanded_goal = goal.unsqueeze(-2).expand_as(predictions)
        expanded_work = work.unsqueeze(-2).expand_as(predictions)
        value = self.potential(predictions, expanded_goal, expanded_work)
        return value[..., -1] + 0.2 * value[..., :-1].sum(-1)


def basis_regularizers(basis, *, frobenius_limit, eps=1e-6):
    """Return off-diagonal cosine penalty and soft Frobenius-limit penalty.

    The cap must be specified by the training protocol. Zero columns contribute
    zero cosine: this penalty alone does not prevent zero-column collapse.
    """
    if frobenius_limit <= 0:
        raise ValueError("frobenius_limit must be positive")
    rank = basis.shape[-1]
    unit = F.normalize(basis, dim=-2, eps=eps)
    gram = unit.transpose(-2, -1) @ unit
    if rank > 1:
        off_diagonal = ~torch.eye(rank, dtype=torch.bool, device=basis.device)
        cosine = gram[..., off_diagonal].square().mean()
    else:
        cosine = basis.sum() * 0
    norm = torch.linalg.matrix_norm(basis, ord="fro", dim=(-2, -1))
    cap = F.relu(norm - frobenius_limit).square().mean()
    return cosine, cap

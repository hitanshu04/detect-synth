"""
Detect-Synth — Training objectives

Holds the one-class objective (D7.3). Binary cross-entropy lives in torch and
needs no wrapper; this module exists because OC-Softmax has margins and a
scale that must be recorded and reproduced exactly.

WHY A SECOND OBJECTIVE EXISTS AT ALL.
    ASVspoof 2019 LA trains on 6 attacks (A01-A06) and evaluates on 13 entirely
    different ones (A07-A19). BCE asks the model to separate two classes, which
    tacitly assumes the training spoof class represents the test spoof class.
    It does not, and every attempt to model the training attacks better made
    generalization worse:

        d41  baseline                                  31.36% eval EER
        d42  + channel coloration (removes shortcut)    24.90%  <- best
        d51  + feature information (adds capability)    26.80%
        d62  + 16 kHz, 2.4x params (adds capability)    29.93%

    d62 reached the best dev EER ever measured here (1.92%) while scoring WORSE
    THAN CHANCE on four unseen attacks — it had learned where the 6 training
    attacks sit, which is not the same skill as detecting synthesis.

Reference: Zhang, Jiang, Duan (2021), "One-class Learning Towards Synthetic
Voice Spoofing Detection", IEEE SPL.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class OCSoftmaxLoss(nn.Module):
    """One-class softmax over the angle to a learnable bonafide centre.

        L = mean( softplus( alpha * (m_y - cos) * s_y ) )

    with s_y = +1 for bonafide and -1 for spoof. That single sign flip is the
    whole mechanism:

        bonafide (y=0)  penalty grows while cos < m_bonafide (0.9)
                        → pulled INTO a tight cone around the centre
        spoof    (y=1)  penalty grows while cos > m_spoof    (0.2)
                        → pushed OUTSIDE a much wider cone

    THE ASYMMETRY IS THE POINT. The two margins leave a large unclaimed region
    (0.2 < cos < 0.9) that training never asks any example to occupy. Anything
    unfamiliar lands there and scores as spoof by default. A BCE head has no
    such region: it learns one boundary, and an unseen attack may fall on the
    bonafide side with full confidence — which is exactly the d62 failure.

    LABEL CONVENTION: 0 = bonafide, 1 = spoof. This matches the rest of the
    codebase (the sigmoid head emits P(synthetic), and the dataset labels spoof
    as 1). The paper writes the target class as y=0, which agrees.

    NUMERICAL NOTE: written as softplus rather than log(1 + exp(.)) — with
    alpha=20 the argument reaches ~±20 routinely, where the naive form
    overflows to inf. softplus is the stable equivalent.
    """

    def __init__(
        self,
        margin_bonafide: float = 0.9,
        margin_spoof: float = 0.2,
        alpha: float = 20.0,
    ) -> None:
        super().__init__()
        if not margin_spoof < margin_bonafide:
            raise ValueError(
                f"margin_spoof ({margin_spoof}) must be < margin_bonafide "
                f"({margin_bonafide}); otherwise the two constraints overlap and "
                f"the unclaimed region that makes rejection the default vanishes."
            )
        self.margin_bonafide = float(margin_bonafide)
        self.margin_spoof = float(margin_spoof)
        self.alpha = float(alpha)

    def forward(self, cos: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Args:
            cos:    [B, 1] or [B] cosine similarity from OCAngularLayer.
            labels: [B, 1] or [B] with 0 = bonafide, 1 = spoof.

        Returns:
            Scalar mean loss.
        """
        cos = cos.reshape(-1)
        labels = labels.reshape(-1).to(cos.dtype)

        # Per-sample margin and sign, selected by label without branching.
        margin = torch.where(
            labels < 0.5,
            torch.full_like(cos, self.margin_bonafide),
            torch.full_like(cos, self.margin_spoof),
        )
        sign = torch.where(
            labels < 0.5, torch.ones_like(cos), -torch.ones_like(cos)
        )
        return torch.nn.functional.softplus(self.alpha * (margin - cos) * sign).mean()

    def extra_repr(self) -> str:
        return (
            f"margin_bonafide={self.margin_bonafide}, "
            f"margin_spoof={self.margin_spoof}, alpha={self.alpha}"
        )

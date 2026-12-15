"""Full-state attention denoiser: a re-implementation of the network of Macarone Palmieri et al.

Reference: A. Macarone-Palmieri et al., "Enhancing quantum state tomography via
resource-efficient attention-based neural networks", Phys. Rev. Research 6,
033248 (2024), arXiv:2309.10616.

The network maps the Cholesky vector of a full-state estimate (projected linear
inversion) to the Cholesky vector of the denoised state,

    F_1..F_K = GELU(Conv1d_{1 -> K}(c_raw))                 K feature vectors of length d^2
    F'       = TransformerBlock(F_1..F_K)                   self-attention among the K vectors
    c_out    = tanh(Conv1d_{K -> 1}(F'))                    vector of length d^2
    rho      = C C^dag / Tr(C C^dag)

and is trained with the loss ||c_target - c_out||^2 + Tr(C_out C_out^dag) of the
reference. The vector layout is that of :func:`gnn_qst.data.features.chol_params`
(diagonal, then real and imaginary parts of the strictly lower triangle).

Differences from the reference: the number of kernels, the kernel size, the number
of attention heads and the width of the feed-forward part of the transformer block
are not given there and are set by :class:`FullStateConfig`. The transformer block
uses the standard pre-normalised residual form (layer normalisation, multi-head
self-attention, layer normalisation, two-layer GELU perceptron). The size of the
network is fixed by the dimension d = 2^L of the full state, so a trained model
applies to one number of qubits.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import equinox as eqx
import jax
import jax.numpy as jnp

from gnn_qst.model.layers import MLP
from gnn_qst.model.physical import params_to_rho


@dataclass(frozen=True)
class FullStateConfig:
    """Hyperparameters of :class:`FullStateAttention`.

    Attributes
    ----------
    n_qubits : number of qubits L; the Cholesky vector has length 4^L
    kernels : number K of convolution kernels (attention tokens)
    kernel_size : length of the one-dimensional convolution kernels
    heads : attention heads (must divide 4^L)
    ff_width : hidden width of the feed-forward part of the transformer block
    seed : initialisation seed
    residual : if True, add the output to the input Cholesky vector, with the last
        convolution initialised to zero, so that the untrained network returns its
        input (as the graph networks do); not part of the reference
    """

    n_qubits: int
    kernels: int = 16
    kernel_size: int = 5
    heads: int = 4
    ff_width: int = 512
    seed: int = 0
    residual: bool = False

    def to_dict(self) -> dict:
        """Plain dict of all fields (for JSON metadata)."""
        return asdict(self)


class FullStateAttention(eqx.Module):
    """Convolution - transformer - convolution network on the full-state Cholesky vector."""

    conv_in: eqx.nn.Conv1d
    norm1: eqx.nn.LayerNorm
    attn: eqx.nn.MultiheadAttention
    norm2: eqx.nn.LayerNorm
    ff: MLP
    conv_out: eqx.nn.Conv1d
    config: FullStateConfig = eqx.field(static=True)

    def __init__(self, config: FullStateConfig):
        D = 4**config.n_qubits
        k = jax.random.split(jax.random.PRNGKey(config.seed), 4)
        pad = config.kernel_size // 2
        self.conv_in = eqx.nn.Conv1d(1, config.kernels, config.kernel_size, padding=pad, key=k[0])
        self.norm1 = eqx.nn.LayerNorm(D)
        self.attn = eqx.nn.MultiheadAttention(config.heads, D, key=k[1])
        self.norm2 = eqx.nn.LayerNorm(D)
        self.ff = MLP(D, D, config.ff_width, 2, key=k[2])
        conv_out = eqx.nn.Conv1d(config.kernels, 1, config.kernel_size, padding=pad, key=k[3])
        if config.residual:
            conv_out = eqx.tree_at(lambda c: (c.weight, c.bias), conv_out,
                                   (jnp.zeros_like(conv_out.weight), jnp.zeros_like(conv_out.bias)))
        self.conv_out = conv_out
        self.config = config

    def __call__(self, c_raw: jnp.ndarray) -> jnp.ndarray:
        """Denoised Cholesky vector (4^L,) from the raw Cholesky vector (4^L,)."""
        f = jax.nn.gelu(self.conv_in(c_raw[None, :]))  # (K, D)
        g = jax.vmap(self.norm1)(f)
        f = f + self.attn(g, g, g)
        f = f + jax.vmap(self.ff)(jax.vmap(self.norm2)(f))
        out = jnp.tanh(self.conv_out(f)[0])
        return c_raw + out if self.config.residual else out


def fullstate_loss(model: FullStateAttention, c_raw: jnp.ndarray, c_target: jnp.ndarray) -> jnp.ndarray:
    """Loss of the reference, averaged over a batch: ||c_target - c_out||^2 + Tr(C_out C_out^dag).

    ``c_raw`` and ``c_target`` have shape (B, 4^L). Since Tr(C C^dag) equals the
    squared norm of the Cholesky vector, the regulariser is ||c_out||^2.
    """
    out = jax.vmap(model)(c_raw)
    return jnp.mean(jnp.sum((c_target - out) ** 2, axis=-1) + jnp.sum(out**2, axis=-1))


def fullstate_hs_loss(model: FullStateAttention, c_raw: jnp.ndarray, rho_target: jnp.ndarray) -> jnp.ndarray:
    """Squared HS distance between the predicted and target full states, averaged over a batch.

    The loss of the graph networks, applied to the full state; not part of the reference.
    """
    rho = fullstate_rho(model, c_raw)
    diff = rho - rho_target
    return jnp.mean(jnp.real(jnp.einsum("bij,bji->b", diff, diff)))


def fullstate_rho(model: FullStateAttention, c_raw: jnp.ndarray) -> jnp.ndarray:
    """Physical full-state density matrices (B, 2^L, 2^L) predicted from raw Cholesky vectors (B, 4^L)."""
    return params_to_rho(jax.vmap(model)(c_raw), 2**model.config.n_qubits)

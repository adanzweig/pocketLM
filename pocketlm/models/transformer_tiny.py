
import math
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F

# --- RMSNorm ---
class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x):
        # Root Mean Square Layer Norm (no bias)
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt()
        x_norm = x / rms
        return self.weight * x_norm

# --- SwiGLU FFN ---
class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_model, d_ff, bias=False)
        self.w3 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x):
        return self.w3(F.silu(self.w1(x)) * self.w2(x))

# --- Rotary Positional Embeddings (RoPE) helpers ---
def build_rope_cache(dim: int, seq_len: int, base: float = 10000.0, device=None, dtype=None):
    """Precompute cos/sin cache for RoPE. dim must be even (we apply to half-dim pairs)."""
    if dim % 2 != 0:
        raise ValueError("RoPE requires an even dimension.")
    if device is None: device = torch.device('cpu')
    if dtype is None: dtype = torch.float32
    half = dim // 2
    # theta: (half,)
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=device, dtype=dtype) / half))
    # positions: (seq_len,)
    t = torch.arange(seq_len, device=device, dtype=dtype)
    freqs = torch.einsum("i,j->ij", t, inv_freq)  # (seq_len, half)
    cos = torch.cos(freqs)  # (seq_len, half)
    sin = torch.sin(freqs)  # (seq_len, half)
    return cos, sin

def apply_rope(x, cos, sin):
    """
    x: (B, n_heads, T, head_dim)
    cos/sin: (T, head_dim/2)
    """
    B, H, T, D = x.size()
    half = D // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    cos = cos[:T, :].unsqueeze(0).unsqueeze(0)  # (1,1,T,half)
    sin = sin[:T, :].unsqueeze(0).unsqueeze(0)  # (1,1,T,half)
    # rotate
    x_rotated_first = x1 * cos - x2 * sin
    x_rotated_second = x1 * sin + x2 * cos
    return torch.cat([x_rotated_first, x_rotated_second], dim=-1)

# --- Attention block with causal masking ---
class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, seq_len: int, rope: bool = True):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.seq_len = seq_len
        self.rope = rope
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)

        if rope:
            # precompute a generous cache; will be sliced in forward
            cos, sin = build_rope_cache(self.head_dim, seq_len*2)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)

        # causal mask (1 for allowed, 0 for masked)
        mask = torch.tril(torch.ones(seq_len, seq_len))
        self.register_buffer("attn_mask", mask, persistent=False)

    def forward(self, x):
        B, T, C = x.size()
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # each: (B, T, H, D)
        # transpose to (B, H, T, D)
        q, k, v = [t.transpose(1, 2) for t in (q, k, v)]

        if self.rope:
            q = apply_rope(q, self.rope_cos, self.rope_sin)
            k = apply_rope(k, self.rope_cos, self.rope_sin)

        # attention weights
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # (B,H,T,T)
        att = att.masked_fill(self.attn_mask[:T, :T] == 0, float('-inf'))
        att = F.softmax(att, dim=-1)
        y = att @ v  # (B,H,T,D)

        y = y.transpose(1, 2).contiguous().view(B, T, self.d_model)
        return self.proj(y)

# --- Transformer block ---
class Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int, seq_len: int, d_ff: int):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, seq_len, rope=True)
        self.norm2 = RMSNorm(d_model)
        self.ff = SwiGLU(d_model, d_ff)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ff(self.norm2(x))
        return x

# --- Full tiny model ---
@dataclass
class PocketConfig:
    vocab_size: int
    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 4
    d_ff: int = 768
    seq_len: int = 256

class PocketTransformer(nn.Module):
    def __init__(self, cfg: PocketConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([
            Block(cfg.d_model, cfg.n_heads, cfg.seq_len, cfg.d_ff) for _ in range(cfg.n_layers)
        ])
        self.norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        # weight tying
        self.tok_emb.weight = self.lm_head.weight

    def forward(self, idx, targets=None):
        # idx: (B, T)
        x = self.tok_emb(idx)  # (B,T,C)

        for blk in self.blocks:
            x = blk(x)

        x = self.norm(x)
        logits = self.lm_head(x)  # (B,T,V)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100)
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens=100, temperature=1.0, top_k=None):
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.seq_len:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-6)
            if top_k is not None:
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, [-1]]] = -float('Inf')
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
        return idx

"""
Shayar-GPT model: the decoder-only Transformer from Karpathy's "Let's build GPT" video.

Shapes use the video's names: B = batch, T = time (positions), C = channels (n_embd).

    idx (B, T)
      -> token embedding + positional embedding        (B, T, C)
      -> n_layer x Block:
             x = x + MultiHeadAttention(LayerNorm(x))  communication between tokens
             x = x + FeedForward(LayerNorm(x))         computation inside each token
      -> final LayerNorm -> lm_head                    (B, T, vocab_size) logits
"""

from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 56
    block_size: int = 256   # maximum context length (T)
    n_embd: int = 384       # channels per token (C)
    n_head: int = 6         # head_size = n_embd // n_head
    n_layer: int = 6        # number of Blocks
    dropout: float = 0.2


class Head(nn.Module):
    """One head of causal self-attention."""

    def __init__(self, config, head_size):
        super().__init__()
        self.key = nn.Linear(config.n_embd, head_size, bias=False)
        self.query = nn.Linear(config.n_embd, head_size, bias=False)
        self.value = nn.Linear(config.n_embd, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(config.block_size, config.block_size)))
        self.dropout = nn.Dropout(config.dropout)
        self.keep_attention = False
        self.attention = None

    def forward(self, x, past_kv=None):
        """x holds only the new tokens. past_kv = (k, v) of the tokens before them, each (B, P, head_size).
        Returns the output for the new tokens and the keys/values of all P + T tokens."""
        B, T, C = x.shape
        k = self.key(x)    # (B, T, head_size)
        q = self.query(x)  # (B, T, head_size), queries only for the new tokens
        v = self.value(x)  # (B, T, head_size)
        past_len = 0
        if past_kv is not None:
            past_len = past_kv[0].shape[1]
            k = torch.cat((past_kv[0], k), dim=1)   # (B, P + T, head_size)
            v = torch.cat((past_kv[1], v), dim=1)
        # affinities, scaled by 1/sqrt(head_size) so softmax stays diffuse at initialization
        wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5  # (B, T, P + T)
        # new token i sits at absolute position past_len + i: it sees every past token and new tokens <= i
        wei = wei.masked_fill(self.tril[past_len:past_len + T, :past_len + T] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)
        if self.keep_attention:
            self.attention = wei.detach()
        wei = self.dropout(wei)
        return wei @ v, (k, v)   # (B, T, head_size)


class MultiHeadAttention(nn.Module):
    """Several heads in parallel; their outputs are concatenated, then mixed by a projection."""

    def __init__(self, config):
        super().__init__()
        head_size = config.n_embd // config.n_head
        self.heads = nn.ModuleList([Head(config, head_size) for _ in range(config.n_head)])
        self.proj = nn.Linear(config.n_embd, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x, past_kv=None):
        """past_kv: one (k, v) per head, or None. Returns the output and the new per-head (k, v)."""
        results = [h(x, None if past_kv is None else past_kv[i]) for i, h in enumerate(self.heads)]
        out = torch.cat([r[0] for r in results], dim=-1)  # (B, T, n_embd)
        return self.dropout(self.proj(out)), [r[1] for r in results]


class FeedForward(nn.Module):
    """Per-token computation: expand to 4 * n_embd, ReLU, project back to n_embd."""

    def __init__(self, config):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(config.n_embd, 4 * config.n_embd),
            nn.ReLU(),
            nn.Linear(4 * config.n_embd, config.n_embd),
            nn.Dropout(config.dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """Transformer block: communication (attention) followed by computation (feed-forward).

    The `x + ...` residual connections give gradients a direct path back to the input,
    which is what makes a deep stack of blocks trainable. LayerNorm is applied before
    each sub-layer ("pre-norm"), as in the video.
    """

    def __init__(self, config):
        super().__init__()
        self.sa = MultiHeadAttention(config)
        self.ffwd = FeedForward(config)
        self.ln1 = nn.LayerNorm(config.n_embd)
        self.ln2 = nn.LayerNorm(config.n_embd)

    def forward(self, x, past_kv=None):
        sa, present = self.sa(self.ln1(x), past_kv)
        x = x + sa
        x = x + self.ffwd(self.ln2(x))
        return x, present


class GPT(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.token_embedding_table = nn.Embedding(config.vocab_size, config.n_embd)
        self.position_embedding_table = nn.Embedding(config.block_size, config.n_embd)
        self.blocks = nn.Sequential(*[Block(config) for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        # small normal init (as in Karpathy's final gpt.py); keeps the initial loss near -ln(1/vocab_size)
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, targets=None, past_kv=None, use_cache=False):
        """past_kv: the cache returned by an earlier call with use_cache=True (per layer, per head (k, v)).
        idx then holds only the tokens after the cached ones. With use_cache=True, also returns the
        cache covering all tokens so far; without it, the return value is (logits, loss) as in training."""
        B, T = idx.shape
        past_len = 0 if past_kv is None else past_kv[0][0][0].shape[1]
        tok_emb = self.token_embedding_table(idx)                                       # (B, T, C)
        pos = torch.arange(past_len, past_len + T, device=idx.device)
        pos_emb = self.position_embedding_table(pos)                                    # (T, C)
        x = tok_emb + pos_emb
        presents = []
        for i, block in enumerate(self.blocks):
            x, present = block(x, None if past_kv is None else past_kv[i])
            presents.append(present)
        x = self.ln_f(x)
        logits = self.lm_head(x)                                                        # (B, T, vocab_size)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(B * T, -1), targets.view(B * T))
        if use_cache:
            return logits, loss, presents
        return logits, loss

    @staticmethod
    def cache_len(past_kv):
        return 0 if past_kv is None else past_kv[0][0][0].shape[1]

    @torch.no_grad()
    def next_logits_cached(self, idx, state):
        """Logits for the last token of idx, reusing state = {"start": ..., "past": ...} between calls.

        The cache covers idx[:, start:start + cache_len]. Only tokens after it are run. When the cache
        would grow past block_size, it is rebuilt from the last block_size // 2 tokens: positions are
        absolute within the window, so shifting the window invalidates every cached key and value.
        """
        bs = self.config.block_size
        start, past = state.get("start", 0), state.get("past")
        new = idx.size(1) - start - self.cache_len(past)
        if self.cache_len(past) + new > bs:
            start, past = idx.size(1) - min(idx.size(1), bs // 2), None
        logits, _, past = self(idx[:, start + self.cache_len(past):], past_kv=past, use_cache=True)
        state["start"], state["past"] = start, past
        return logits[:, -1, :]

    @torch.no_grad()
    def generate_cached(self, idx, max_new_tokens, temperature=1.0, top_k=None, stop_token=None):
        """Same as generate(), but each step only runs the new token through the model (KV cache).
        Identical output to generate() as long as the sequence fits in block_size."""
        state = {}
        for _ in range(max_new_tokens):
            logits = self.next_logits_cached(idx, state) / max(temperature, 1e-5)
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
            if stop_token is not None and idx.size(1) >= 2 and (idx[0, -2:] == stop_token).all():
                break
        return idx

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, stop_token=None):
        """Sample tokens one at a time. Stops early when `stop_token` is produced twice in a row."""
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.config.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-5)
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
            if stop_token is not None and idx.size(1) >= 2 and (idx[0, -2:] == stop_token).all():
                break
        return idx

    def keep_attention(self, on=True):
        for block in self.blocks:
            for head in block.sa.heads:
                head.keep_attention = on
                head.attention = None

    def attention_maps(self):
        """Attention weights from the last forward pass: list over layers of (n_head, T, P + T) for batch
        item 0, where T is the number of tokens passed in and P the number of cached ones."""
        return [torch.stack([h.attention[0] for h in block.sa.heads]) for block in self.blocks]

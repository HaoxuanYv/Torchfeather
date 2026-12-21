import math

import torch

from torchfeather.model.model_args import DeepSeekV3ModelArgs

def precompute_freqs_cis(args: DeepSeekV3ModelArgs) -> torch.Tensor:
  dim = args.qk_rope_head_dim
  seqlen = args.max_seq_len
  beta_fast = args.beta_fast
  beta_slow = args.beta_slow
  base = args.rope_theta
  factor = args.rope_factor

  # Basic rope frequency calculation
  freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype= torch.float32) / dim))

  # Create position indices
  t = torch.arange(seqlen)

  # Outer product: [positions] x [frequencies]
  freqs = torch.outer(t, freqs)

  # Convert to complex exponentials: e^(i * freq * pos)
  freqs_cis = torch.polar(torch.ones_like(freqs), freqs)
  return freqs_cis
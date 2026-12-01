# Modified for MeRM: package imports only; see SOURCE.json and LICENSE.
# Hunyuan 3D is licensed under the TENCENT HUNYUAN NON-COMMERCIAL LICENSE AGREEMENT.
# Stripped version: only CrossAttentionProcessor retained (no SageAttention, no FlashVDM).

import torch.nn.functional as F


class CrossAttentionProcessor:
    def __call__(self, attn, q, k, v):
        out = F.scaled_dot_product_attention(q, k, v)
        return out

"""Per-instance SDPA integration; official RAE source and weight keys stay intact."""

from types import MethodType

import torch


def sdpa_forward(self, hidden_states, head_mask=None, output_attentions=False):
    if head_mask is not None or output_attentions:
        # Preserve the author's attention-map and head-mask semantics.
        return type(self).forward(self, hidden_states, head_mask, output_attentions)
    query, key, value = (
        self.transpose_for_scores(projection(hidden_states))
        for projection in (self.query, self.key, self.value)
    )
    context = torch.nn.functional.scaled_dot_product_attention(
        query,
        key,
        value,
        dropout_p=self.dropout.p if self.training else 0.0,
    )
    context = context.permute(0, 2, 1, 3).contiguous()
    return (context.view(*context.shape[:-2], self.all_head_size),)


def enable_decoder_sdpa(decoder):
    for layer in decoder.decoder_layers:
        attention = layer.attention.attention
        attention.forward = MethodType(sdpa_forward, attention)

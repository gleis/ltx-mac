"""Use Transformers 5.15+ layer-specific Gemma rotary dimensions.

Remove once ltx-core populates rotary buffers using per_layer_config itself.
Gemma 3 and older Transformers configs retain upstream's existing path.
"""

from __future__ import annotations

from typing import Any

import torch
from ltx_core.text_encoders.gemma.encoders import encoder_configurator
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

_original_populate = encoder_configurator._populate_rotary_v5


def _populate_rotary(l_model: Any, config: Any) -> None:
    per_layer_config = getattr(config, "per_layer_config", None)
    if per_layer_config is None:
        _original_populate(l_model, config)
        return

    rotary = l_model.rotary_emb
    for layer_type in dict.fromkeys(config.layer_types):
        layer_config = per_layer_config[layer_type]
        params = layer_config.rope_parameters[layer_type]
        if params is None:
            continue
        rope_type = params["rope_type"]
        if rope_type == "default":
            initializer = rotary.compute_default_rope_parameters
        else:
            initializer = ROPE_INIT_FUNCTIONS[rope_type]
        # The resolved layer config already carries the global layer's wider
        # head_dim. Passing the parent config raises or uses the wrong width.
        with torch.device("cpu"):
            inv_freq, scaling = initializer(layer_config, layer_type=layer_type, device=torch.device("cpu"))
        rotary.register_buffer(f"{layer_type}_inv_freq", inv_freq, persistent=False)
        rotary.register_buffer(f"{layer_type}_original_inv_freq", inv_freq.clone(), persistent=False)
        setattr(rotary, f"{layer_type}_attention_scaling", scaling)


def install() -> None:
    encoder_configurator._populate_rotary_v5 = _populate_rotary

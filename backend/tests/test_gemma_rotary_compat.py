from __future__ import annotations

import pytest
import torch
from transformers import AutoModelForImageTextToText, Gemma3Config, Gemma4Config, Gemma4UnifiedConfig
from transformers.models.gemma4.configuration_gemma4 import Gemma4VisionConfig

from ltx_core.text_encoders.gemma.encoders import encoder_configurator
from ltx_core.text_encoders.gemma.encoders.base_encoder import LTXGemmaTextEncoder
from services.patches import gemma_per_layer_rope


@pytest.mark.parametrize("family", ["gemma3", "gemma4", "gemma4_unified"])
def test_meta_loaded_gemma_restores_each_layer_types_rotary_dimensions(family: str) -> None:
    configs = {
        "gemma3": Gemma3Config(),
        "gemma4": Gemma4Config(vision_config=Gemma4VisionConfig()),
        "gemma4_unified": Gemma4UnifiedConfig(),
    }
    config = configs[family]
    with torch.device("meta"):
        model = AutoModelForImageTextToText.from_config(config)
    rotary = model.model.language_model.rotary_emb
    expected = type(rotary)(config.text_config)

    gemma_per_layer_rope.install()
    populate = getattr(encoder_configurator, f"_create_and_populate_{family if family != 'gemma4' else 'gemma4_dense'}")
    populate(LTXGemmaTextEncoder(model=model))

    for layer_type in dict.fromkeys(config.text_config.layer_types):
        for suffix in ("inv_freq", "original_inv_freq"):
            name = f"{layer_type}_{suffix}"
            actual = getattr(rotary, name)
            assert actual.device.type == "cpu"
            torch.testing.assert_close(actual, getattr(expected, name))
        assert getattr(rotary, f"{layer_type}_attention_scaling") == getattr(
            expected, f"{layer_type}_attention_scaling"
        )

    if family == "gemma4":
        vision_rotary = model.model.vision_tower.encoder.rotary_emb
        expected_vision = type(vision_rotary)(config.vision_config)
        assert vision_rotary.inv_freq.device.type == "cpu"
        torch.testing.assert_close(vision_rotary.inv_freq, expected_vision.inv_freq)
        torch.testing.assert_close(vision_rotary.original_inv_freq, expected_vision.original_inv_freq)

"""The Gemma-specific extension points selected by scripts/miles.patch."""

from miles.backends.fsdp_utils.adaptations.arch_adapter import ArchAdapter
from miles.backends.fsdp_utils.hf_weight_iterator import FSDPHfWeightIterator

from .lora import attach, merged_weights


class GemmaAdapter(ArchAdapter):
    model_types = frozenset({"gemma3_text"})
    passes_attention_packing_kwargs = True

    def patch_model(self, model, args):
        attach(model)


class GemmaIterator(FSDPHfWeightIterator):
    def _iter_hf_param_units(self, weights, *, materialize):
        units = super()._iter_hf_param_units(weights, materialize=materialize)
        for pair in merged_weights(pair for unit in units for pair in unit):
            yield [pair]

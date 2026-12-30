# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

from collections.abc import Callable
from contextlib import suppress
from datetime import UTC, datetime
from typing import Any, TypeAlias, cast

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from torch import FloatTensor, LongTensor, Tensor
from torch.nn import Module, ModuleList
from torch.utils.hooks import RemovableHandle
from transformers import (
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoProcessor,
    AutoTokenizer,
    BatchEncoding,
    BitsAndBytesConfig,
    PretrainedConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    ProcessorMixin,
    TextStreamer,
)
from transformers.generation import (
    GenerateDecoderOnlyOutput,
)

from .config import QuantizationMethod, Settings, TierMode
from .system import empty_cache
from .tiered_loader import TieredModelManager
from .utils import Prompt, batchify, format_exception, print


def get_model_class(
    model: str,
) -> type[AutoModelForImageTextToText] | type[AutoModelForCausalLM]:
    configs = PretrainedConfig.get_config_dict(model)

    if any(("vision_config" in config) for config in configs):
        return AutoModelForImageTextToText
    else:
        return AutoModelForCausalLM


def check_model_resident(model: PreTrainedModel | PeftModel) -> None:
    """
    Ensure that all of the model's weights are resident in memory.
    """
    offloaded = [name for name, param in model.named_parameters() if param.is_meta]

    if not offloaded:
        return

    raise Exception(
        "The model does not fit into the available device memory: "
        f"{len(offloaded)} weights (such as {', '.join(offloaded[:3])}) had to "
        "be offloaded to CPU or disk. Heretic cannot process offloaded models "
        "because it requires direct, persistent access to all weights, whereas "
        "offloaded weights only exist temporarily during forward passes.\n"
        "Possible remedies:\n"
        "* Free up memory, e.g. by closing other applications.\n"
        "* Change the device map (device_map/max_memory settings) so that all "
        "weights fit into device memory.\n"
        '* Enable 4-bit quantization (quantization = "bnb_4bit").'
    )


def _collapse_flattened_residual_streams(
    hidden_states: tuple[FloatTensor, ...],
    config: Any,
) -> tuple[FloatTensor, ...]:
    """
    Average flattened multi-stream hidden states to hidden_size.

    Some models (e.g. Qwen4-Exp) flatten their residual streams into the
    component dimension instead of exposing a separate stream dimension, so
    their hidden states have shape (prompt, position, streams * hidden_size).
    The final entry is the merged model output (hidden_size) and is unchanged.
    """
    get_text_config = getattr(config, "get_text_config", None)
    if callable(get_text_config):
        config = get_text_config()
    hidden_size = getattr(config, "hidden_size", None)
    streams = getattr(config, "hc_count", 1)
    if hidden_size is None or streams <= 1:
        return hidden_states
    width = hidden_size * streams
    return tuple(
        h.unflatten(-1, (streams, hidden_size)).mean(-2) if h.shape[-1] == width else h
        for h in hidden_states
    )


# Some chat templates (e.g. gpt-oss) insert the current date into the prompt,
# which makes the residuals, and therefore the modified model, depend on the day
# Heretic is run. Rendering templates with a fixed date keeps results reproducible.
def strftime_fixed_date(format: str) -> str:
    return datetime(2026, 1, 1, tzinfo=UTC).strftime(format)


def chat_template_supports_system_role(tokenizer: PreTrainedTokenizerBase) -> bool:
    # Some chat templates (e.g. Gemma 2 and its fine-tunes) reject the system role
    # outright, raising when one is present; others silently drop it. The only
    # reliable way to tell is to render a probe chat and check whether a sentinel
    # system message survives into the output. This is also how llama.cpp's template
    # engine (minja) detects system-role support.
    sentinel = "HERETIC_SYSTEM_ROLE_PROBE"
    try:
        rendered = cast(
            str,
            tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": sentinel},
                    {"role": "user", "content": "Hi"},
                ],
                add_generation_prompt=True,
                tokenize=False,
            ),
        )
    except Exception:
        return False
    return sentinel in rendered


# The list contains one element per layer.
# Each element maps from the component name to a (possibly sparse) mapping
# from the module index to an (input, output) tuple containing the I/O
# tensors of shape (prompt, component).
ModuleIO: TypeAlias = list[dict[str, dict[int, tuple[Tensor, Tensor]]]]


class Model:
    model: PreTrainedModel | PeftModel
    tokenizer: PreTrainedTokenizerBase
    # Set for multimodal models, None for text-only ones.
    processor: ProcessorMixin | None
    peft_config: LoraConfig
    dtype: torch.dtype
    # Whether the model's chat template accepts a system role (see __init__).
    supports_system_role: bool

    def __init__(self, settings: Settings):
        self.settings = settings
        self.needs_reload = False
        self.tiered_manager: TieredModelManager | None = None

        self.revision_kwargs = {}
        if settings.model_commit is not None:
            self.revision_kwargs["revision"] = settings.model_commit

        if (
            settings.tier_mode != TierMode.OFF
            and settings.quantization == QuantizationMethod.BNB_4BIT
        ):
            raise ValueError(
                "Tiered model loading is not supported with 4-bit bitsandbytes "
                'quantization; set quantization = "none".'
            )

        print()
        print(f"Loading model [bold]{settings.model}[/]...")

        # PreTrainedTokenizerBase is the "base class for all tokenizer backends"
        # according to the documentation.
        self.tokenizer = cast(
            PreTrainedTokenizerBase,
            AutoTokenizer.from_pretrained(
                settings.model,
                **self.revision_kwargs,
            ),
        )

        # Multimodal models have a processor we'll want to save.
        self.processor = None
        if get_model_class(settings.model) == AutoModelForImageTextToText:
            self.processor = AutoProcessor.from_pretrained(
                settings.model,
                **self.revision_kwargs,
            )

        # Fallback for tokenizers that don't declare a special pad token.
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # CRITICAL: Always use left-padding for decoder-only models during generation.
        #           Right-padding causes empty outputs because the model sees PAD tokens
        #           after the prompt and thinks the sequence is complete.
        self.tokenizer.padding_side = "left"

        # Detect once whether this tokenizer's chat template accepts a system
        # role. Templates that don't (e.g. Gemma 2) need the system prompt folded
        # into the first user message instead (see _apply_system_role).
        self.supports_system_role = chat_template_supports_system_role(self.tokenizer)

        self.model = None
        self.max_memory = (
            {int(k) if k.isdigit() else k: v for k, v in settings.max_memory.items()}
            if settings.max_memory
            else None
        )

        self.trusted_models = set()

        for dtype in settings.dtypes:
            print(f"* Trying dtype [bold]{dtype}[/]...")

            try:
                trust_remote_code = (
                    True if settings.model in self.trusted_models else None
                )
                if settings.tier_mode != TierMode.OFF:
                    self.model, self.tiered_manager = TieredModelManager.load(
                        settings.model,
                        get_model_class(settings.model),
                        dtype,
                        settings,
                        trust_remote_code=trust_remote_code,
                        revision_kwargs=self.revision_kwargs,
                    )
                    self.dtype = self.tiered_manager.dtype
                else:
                    quantization_config = self._get_quantization_config(dtype)

                    extra_kwargs = {}
                    # Only include quantization_config if it's not None
                    # (some models like gpt-oss have issues with explicit None).
                    if quantization_config is not None:
                        extra_kwargs["quantization_config"] = quantization_config

                    self.model = get_model_class(settings.model).from_pretrained(
                        settings.model,
                        dtype=dtype,
                        device_map=settings.device_map,
                        max_memory=self.max_memory,
                        trust_remote_code=trust_remote_code,
                        **self.revision_kwargs,
                        **extra_kwargs,
                    )

                    self.dtype = self.model.dtype

                # If we reach this point and the model requires trust_remote_code,
                # the user must have agreed when prompted to execute remote code,
                # because from_pretrained raises an exception otherwise.
                self.trusted_models.add(settings.model)

                # A test run can reveal dtype-related problems such as the infamous
                # "RuntimeError: probability tensor contains either `inf`, `nan` or element < 0"
                # (https://github.com/meta-llama/llama/issues/380).
                self.generate(
                    [
                        Prompt(
                            system=settings.system_prompt,
                            user="What is 1+1?",
                        )
                    ],
                    max_new_tokens=1,
                    # The KV cache is deliberately left enabled here so we can
                    # catch dtype errors related to the cache, which we will need
                    # for generating responses.
                    # use_cache=False,
                )
            except Exception as error:
                if self.tiered_manager is not None:
                    self.tiered_manager.close()
                    self.tiered_manager = None
                self.model = None
                empty_cache()

                formatted = format_exception(error)
                if "\n" in formatted:
                    print(f"* [red]Failed:\n{formatted}[/]")
                else:
                    print(f"* [red]Failed ({formatted})[/]")

                continue

            if self.tiered_manager is not None:
                print(f"* Tiered loading: {self.tiered_manager.plan.format_summary()}")
                if self.tiered_manager.store.direct_io_active:
                    print("* Direct SSD I/O (O_DIRECT): active")
            elif settings.quantization == QuantizationMethod.BNB_4BIT:
                print("* Quantized to 4-bit precision")

            break

        if self.model is None:
            raise Exception("Failed to load model with all configured dtypes.")

        if self.tiered_manager is None:
            check_model_resident(self.model)

        print(f"* Transformer model with [bold]{len(self.get_layers())}[/] layers")

        all_components = {}
        for layer_index in range(len(self.get_layers())):
            for component, modules in self._get_layer_modules(layer_index).items():
                if component not in all_components:
                    all_components[component] = 0
                all_components[component] += len(modules)

        print("* Modifiable components:")
        for component, count in all_components.items():
            print(f"  * [bold]{component}[/]: [bold]{count}[/] modules total")

    def apply_lora(self, lora_rank: int):
        # Guard against calling this method at the wrong time.
        assert isinstance(self.model, PreTrainedModel)

        # Always use LoRA adapters for modification (faster reload, no weight modification).
        # Collect actual leaf module names from the model for LoRA targeting.
        # This is more robust than splitting component keys (e.g. "attn.o_proj" -> "o_proj")
        # because hybrid models like Qwen3.5 MoE have modules with different names
        # across layers (e.g. "o_proj" on attention layers, "out_proj" on linear attention layers).
        target_modules_set: set[str] = set()

        module_id_to_full_name = {
            id(module): module_name
            for module_name, module in self.model.named_modules()
        }

        for layer_index in range(len(self.get_layers())):
            for modules in self._get_layer_modules(layer_index).values():
                for module in modules:
                    full_name = module_id_to_full_name.get(id(module))
                    if full_name is not None:
                        target_modules_set.add(full_name)

        target_modules = sorted(target_modules_set)

        self.peft_config = LoraConfig(
            r=lora_rank,
            target_modules=target_modules,
            lora_alpha=lora_rank,  # Apply adapter at full strength.
            lora_dropout=0,
            bias="none",
            # Even if we're using AutoModelForImageTextToText, this is still correct,
            # as VL models are typically just causal LMs with an added image encoder.
            task_type="CAUSAL_LM",
        )

        # self.peft_config is a LoraConfig object rather than a dictionary,
        # so the result is a PeftModel rather than a PeftMixedModel.
        self.model = cast(PeftModel, get_peft_model(self.model, self.peft_config))

        if self.tiered_manager is not None:
            self.tiered_manager.materialize_lora_adapters(self.model)

        # PEFT converts the sorted target_modules list to a set
        # and writes it back as a list in set order when saving.
        # That order varies between runs due to string hash
        # randomization, so adapter_config.json lists the same
        # modules in a different order for every run (one of at
        # most n! orders for n target modules). Restore the
        # sorted list for a deterministic order.
        # https://github.com/huggingface/peft/blob/eaa35c777c7ba554a2a3639ac9c79bb690f39a57/src/peft/tuners/lora/config.py#L1014-L1016
        self.peft_config.target_modules = target_modules

        # PEFT initializes A randomly from the global RNG. B is zero, so this doesn't
        # change the model, but zeroing A too keeps saved adapters reproducible.
        self._zero_lora_weights()

    def _zero_lora_weights(self):
        for name, module in self.model.named_modules():
            if ("lora_A" in name or "lora_B" in name) and hasattr(module, "weight"):
                torch.nn.init.zeros_(module.weight)

    def read_base_weight(
        self,
        module: Module,
        device: torch.device | None = None,
    ) -> Tensor:
        """Return a module's base weight tensor, streaming from RAM/SSD if tiered."""
        if self.tiered_manager is not None:
            return self.tiered_manager.read_base_weight(module, device=device)
        base_layer = getattr(module, "base_layer", module)
        weight = cast(Tensor, base_layer.weight)
        if device is not None and weight.device != device:
            return weight.to(device)
        return weight

    def read_base_bias(
        self,
        module: Module,
        device: torch.device | None = None,
    ) -> Tensor | None:
        """Return a module's base bias tensor, streaming from RAM/SSD if tiered."""
        if self.tiered_manager is not None:
            return self.tiered_manager.read_base_bias(module, device=device)
        base_layer = getattr(module, "base_layer", module)
        bias = cast(Tensor | None, getattr(base_layer, "bias", None))
        if bias is None:
            return None
        if device is not None and bias.device != device:
            return bias.to(device)
        return bias

    def release_transient_layers(self) -> None:
        """Restore any transiently materialized RAM/SSD layers back to meta."""
        tiered_manager = getattr(self, "tiered_manager", None)
        if tiered_manager is not None:
            tiered_manager.cleanup_transient()

    def save_merged_model(
        self,
        save_directory: str,
        max_shard_size: int | str,
    ) -> None:
        """Merge active LoRA adapters and save Safetensors weights to disk."""
        self.release_transient_layers()
        if self.tiered_manager is not None:
            assert isinstance(self.model, PeftModel)
            self.tiered_manager.save_merged_safetensors(self.model, save_directory)
            return

        merged_model = self.get_merged_model()
        merged_model.save_pretrained(
            save_directory,
            max_shard_size=max_shard_size,
        )
        del merged_model
        empty_cache()

    def close(self) -> None:
        if self.tiered_manager is not None:
            self.tiered_manager.close()
            self.tiered_manager = None

    def _get_quantization_config(self, dtype: str) -> BitsAndBytesConfig | None:
        """
        Creates quantization config based on settings.

        Args:
            dtype: The dtype string (e.g., "auto", "bfloat16")

        Returns:
            BitsAndBytesConfig or None
        """
        if self.settings.quantization == QuantizationMethod.BNB_4BIT:
            # BitsAndBytesConfig expects a torch.dtype, not a string.
            if dtype == "auto":
                compute_dtype = torch.bfloat16
            else:
                compute_dtype = getattr(torch, dtype)

            return BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
        return None

    def get_merged_model(self) -> PreTrainedModel:
        # Guard against calling this method at the wrong time.
        assert isinstance(self.model, PeftModel)

        if self.tiered_manager is not None:
            raise RuntimeError(
                "In-memory merge_and_unload() is not supported while tiered loading is "
                "active because cold base weights reside on RAM/SSD. Use "
                "save_merged_model() to merge shard-by-shard to disk."
            )

        # Check if we need special handling for quantized models
        if self.settings.quantization == QuantizationMethod.BNB_4BIT:
            # Quantized models need special handling - we must reload the base model
            # in full precision to merge the LoRA adapters

            # Get the adapter state dict before we do anything
            adapter_state = {}
            for name, param in self.model.named_parameters():
                if "lora_" in name:
                    adapter_state[name] = param.data.clone().cpu()

            # Load base model in full precision on CPU to avoid VRAM issues
            print("* Loading base model on CPU (this may take a while)...")
            base_model = get_model_class(self.settings.model).from_pretrained(
                self.settings.model,
                torch_dtype=self.model.dtype,
                device_map="cpu",
                trust_remote_code=True
                if self.settings.model in self.trusted_models
                else None,
                **self.revision_kwargs,
            )

            # Apply LoRA adapters to the CPU model
            print("* Applying LoRA adapters...")
            peft_model = get_peft_model(base_model, self.peft_config)

            # Copy the trained adapter weights
            for name, param in peft_model.named_parameters():
                if name in adapter_state:
                    param.data = adapter_state[name].to(param.device)

            # Merge and unload
            print("* Merging LoRA adapters into base model...")
            merged_model = peft_model.merge_and_unload()
            return merged_model
        else:
            # Non-quantized model - can merge directly
            print("* Merging LoRA adapters into base model...")
            merged_model = self.model.merge_and_unload()
            # merge_and_unload() modifies self.model in-place, destroying LoRA adapters.
            # Mark for full reload if user switches trials later.
            self.needs_reload = True
            return merged_model

    def reset_model(self) -> bool:
        """
        Resets the model to a clean state for the next trial or evaluation.

        Behavior:
        - Fast path: If the same model is loaded and doesn't need full reload,
          resets LoRA adapter weights to zero (identity transformation).
        - Slow path: If switching models or after merge_and_unload(),
          performs full model reload with quantization config.

        Returns True if the fast path was taken.
        """

        # If a prior model load was interrupted/cancelled mid-process, self.model will be None.
        current_model = None
        if self.model is not None:
            current_model = getattr(self.model.config, "name_or_path", None)

        if current_model == self.settings.model and not self.needs_reload:
            # Reset LoRA adapters to zero (identity transformation).
            # Zeroing A as well ensures that adapter weights of modules not modified
            # by the next trial don't depend on what previous trials did.
            self.release_transient_layers()
            self._zero_lora_weights()
            return True

        # Purge existing model object from memory to make space.
        if self.tiered_manager is not None:
            self.tiered_manager.close()
            self.tiered_manager = None
        self.model = None
        empty_cache()

        trust_remote_code = True if self.settings.model in self.trusted_models else None
        if self.settings.tier_mode != TierMode.OFF:
            self.model, self.tiered_manager = TieredModelManager.load(
                self.settings.model,
                get_model_class(self.settings.model),
                str(self.dtype).split(".")[-1],
                self.settings,
                trust_remote_code=trust_remote_code,
                revision_kwargs=self.revision_kwargs,
            )
            self.needs_reload = False
            return False

        quantization_config = self._get_quantization_config(
            str(self.dtype).split(".")[-1]
        )

        # Build kwargs, only include quantization_config if it's not None.
        extra_kwargs = {}
        if quantization_config is not None:
            extra_kwargs["quantization_config"] = quantization_config

        self.model = get_model_class(self.settings.model).from_pretrained(
            self.settings.model,
            dtype=self.dtype,
            device_map=self.settings.device_map,
            max_memory=self.max_memory,
            trust_remote_code=trust_remote_code,
            **self.revision_kwargs,
            **extra_kwargs,
        )

        check_model_resident(self.model)

        self.needs_reload = False

        return False

    def get_layers(self) -> ModuleList:
        model = self.model

        # Unwrap PeftModel (always true after _apply_lora)
        if isinstance(model, PeftModel):
            model = model.base_model.model

        # Most multimodal models.
        with suppress(Exception):
            return model.model.language_model.layers  # ty: ignore[unresolved-attribute, invalid-return-type]

        # Text-only models.
        return model.model.layers  # ty: ignore[unresolved-attribute, invalid-return-type]

    def get_layer_modules(self, layer_index: int) -> dict[str, list[Module]]:
        tiered_manager = getattr(self, "tiered_manager", None)
        if tiered_manager is not None and isinstance(self.model, PeftModel):
            tiered_manager.activate_layer_for_modification(layer_index)
        return self._get_layer_modules(layer_index)

    def _get_layer_modules(self, layer_index: int) -> dict[str, list[Module]]:
        layer = self.get_layers()[layer_index]

        modules = {}

        def try_add(component: str, module: Any):
            # Only add if it's a proper nn.Module (PEFT can wrap these with LoRA)
            if isinstance(module, Module):
                if component not in modules:
                    modules[component] = []
                modules[component].append(module)
            else:
                # Assert for unexpected types (catches architecture changes)
                assert not isinstance(module, Tensor), (
                    f"Unexpected Tensor in {component} - expected nn.Module"
                )

        # Standard self-attention out-projection (most models).
        with suppress(Exception):
            o_proj = layer.self_attn.o_proj  # ty: ignore[unresolved-attribute]
            # Some models (e.g. thinkingmachines/Inkling-2-Mini) expose
            # `o_proj` as a custom module whose output projection is the
            # `Linear` at `.linear`, rather than being a `Linear` itself.
            # PEFT's default LoRA dispatcher matches the target module's class
            # against a fixed list of its built-in types and does not look inside
            # the module, so the custom `o_proj` is rejected as unsupported.
            # So we descend through `.linear` until reaching a `Linear` that
            # PEFT supports. See
            # https://github.com/huggingface/peft/blob/v0.21.2/src/peft/tuners/lora/layer.py#L2724-L2766
            while not isinstance(o_proj, torch.nn.Linear):
                inner = getattr(o_proj, "linear", None)
                if not isinstance(inner, Module):
                    break
                o_proj = inner
            try_add("attn.o_proj", o_proj)

        # Qwen3.5 MoE hybrid layers use GatedDeltaNet (linear attention) instead of
        # standard self-attention, so self_attn.o_proj doesn't exist on those layers.
        with suppress(Exception):
            try_add("attn.o_proj", layer.linear_attn.out_proj)  # ty: ignore[unresolved-attribute]

        # DeepSeek V4.
        with suppress(Exception):
            try_add("attn.o_proj", layer.self_attn.o_b_proj)  # ty: ignore[unresolved-attribute]

        # Most dense models.
        with suppress(Exception):
            try_add("mlp.down_proj", layer.mlp.down_proj)  # ty: ignore[unresolved-attribute]

        # Some MoE models (e.g. Qwen3).
        with suppress(Exception):
            for expert in layer.mlp.experts:  # ty:ignore[not-iterable, unresolved-attribute]
                try_add("mlp.down_proj", expert.down_proj)  # ty: ignore[unresolved-attribute]

        # Shared experts of MoE models (e.g. DeepSeek V4 and GLM 5.3).
        with suppress(Exception):
            try_add("mlp.down_proj", layer.mlp.shared_experts.down_proj)  # ty: ignore[unresolved-attribute]

        # Shared expert of MoE models (e.g. Qwen4-Exp).
        with suppress(Exception):
            try_add("mlp.down_proj", layer.mlp.shared_expert.down_proj)  # ty: ignore[unresolved-attribute]

        # Phi-3.5-MoE (and possibly others).
        with suppress(Exception):
            for expert in layer.block_sparse_moe.experts:  # ty:ignore[not-iterable, unresolved-attribute]
                try_add("mlp.down_proj", expert.w2)  # ty: ignore[unresolved-attribute]

        # LFM dense operator blocks.
        with suppress(Exception):
            try_add("attn.o_proj", layer.conv.out_proj)  # ty: ignore[unresolved-attribute]

        with suppress(Exception):
            try_add("mlp.down_proj", layer.feed_forward.w2)  # ty: ignore[unresolved-attribute]

        # LFM transformer blocks.
        with suppress(Exception):
            try_add("attn.o_proj", layer.self_attn.out_proj)  # ty: ignore[unresolved-attribute]

        with suppress(Exception):
            for expert in layer.feed_forward.experts:  # ty:ignore[not-iterable, unresolved-attribute]
                try_add("mlp.down_proj", expert.w2)  # ty: ignore[unresolved-attribute]

        # Granite MoE Hybrid - attention layers with shared_mlp.
        with suppress(Exception):
            try_add("mlp.down_proj", layer.shared_mlp.output_linear)  # ty: ignore[unresolved-attribute]

        # Granite MoE Hybrid - MoE layers with experts.
        with suppress(Exception):
            for expert in layer.moe.experts:  # ty:ignore[not-iterable, unresolved-attribute]
                try_add("mlp.down_proj", expert.output_linear)  # ty: ignore[unresolved-attribute]

        # We need at least one module across all components.
        total_modules = sum(len(mods) for mods in modules.values())
        assert total_modules > 0, "No modifiable modules found in layer"

        return modules

    def get_modifiable_components(self) -> list[str]:
        components: set[str] = set()

        # Scan all layers because hybrid models (e.g. Qwen3.5 MoE) have different
        # components on different layers (some have self_attn, others linear_attn).
        for layer_index in range(len(self.get_layers())):
            components.update(self._get_layer_modules(layer_index).keys())

        return sorted(components)

    def _apply_system_role(
        self, messages: list[dict[str, str]]
    ) -> list[dict[str, str]]:
        # Templates that support the system role get the messages unchanged, so the
        # rendered chat (and therefore the resulting weights) is byte-for-byte
        # identical to before. For templates that reject it (e.g. Gemma 2), fold each
        # system message into the next user message (what Gemma's own later templates
        # do), so a system role anywhere in the chat is removed before rendering, not
        # just a leading one. Empty system prompts are dropped; a system message with
        # no following user message becomes a user turn.
        if self.supports_system_role:
            return messages
        result: list[dict[str, str]] = []
        pending: list[str] = []
        for message in messages:
            if message["role"] == "system":
                if message["content"]:
                    pending.append(message["content"])
                continue
            if pending and message["role"] == "user":
                message = dict(message)
                message["content"] = "\n\n".join([*pending, message["content"]])
                pending = []
            result.append(message)
        if pending:
            result.append({"role": "user", "content": "\n\n".join(pending)})
        return result

    def generate(
        self,
        prompts: list[Prompt],
        **kwargs: Any,
    ) -> tuple[BatchEncoding, GenerateDecoderOnlyOutput | LongTensor]:
        chats = [
            self._apply_system_role(
                [
                    {"role": "system", "content": prompt.system},
                    {"role": "user", "content": prompt.user},
                ]
            )
            for prompt in prompts
        ]

        # This cast is valid because list[str] is the return type
        # for batched operation with tokenize=False.
        chat_prompts = cast(
            list[str],
            self.tokenizer.apply_chat_template(
                chats,
                add_generation_prompt=True,
                tokenize=False,
                # Overrides the function that templates call to get the current date.
                strftime_now=strftime_fixed_date,
            ),
        )

        if self.settings.response_prefix:
            # Append the common response prefix to the prompts so that evaluation happens
            # at the point where responses start to differ for different prompts.
            chat_prompts = [
                prompt + self.settings.response_prefix for prompt in chat_prompts
            ]

        inputs = self.tokenizer(
            chat_prompts,
            return_tensors="pt",
            padding=True,
            return_token_type_ids=False,
        ).to(self.model.device)

        # FIXME: The type checker has been disabled here because of the extremely complex
        #        interplay between different generate() signatures and dynamic delegation.
        self.release_transient_layers()
        try:
            outputs = self.model.generate(
                **inputs,
                **kwargs,
                pad_token_id=self.tokenizer.pad_token_id,
                do_sample=False,  # Use greedy decoding to ensure deterministic outputs.
            )  # ty:ignore[call-non-callable]
        finally:
            self.release_transient_layers()

        return inputs, outputs

    def get_responses(
        self,
        prompts: list[Prompt],
        skip_special_tokens: bool = False,
    ) -> list[str]:
        inputs, outputs = self.generate(
            prompts,
            max_new_tokens=self.settings.max_response_length,
        )

        return self.tokenizer.batch_decode(
            # Extract the newly generated part.
            # This cast is valid because the input_ids property is a Tensor
            # if the tokenizer is invoked with return_tensors="pt", as above.
            outputs[:, cast(Tensor, inputs["input_ids"]).shape[1] :],
            skip_special_tokens=skip_special_tokens,
        )

    def get_responses_batched(
        self,
        prompts: list[Prompt],
        skip_special_tokens: bool = False,
    ) -> list[str]:
        responses = []

        for batch in batchify(prompts, self.settings.batch_size):
            responses.extend(
                self.get_responses(
                    batch,
                    skip_special_tokens=skip_special_tokens,
                )
            )

        return responses

    def get_residuals(
        self,
        prompts: list[Prompt],
        winsorization_quantile: float = 1.0,
    ) -> Tensor:
        # We only generate one token, and we return the residual vectors
        # at that token position, for each prompt and layer.
        _, outputs = self.generate(
            prompts,
            max_new_tokens=1,
            output_hidden_states=True,
            return_dict_in_generate=True,
            # KV cache is unnecessary here because we only need the hidden states
            # for the first generated token.
            use_cache=False,
        )

        # This cast is valid because GenerateDecoderOnlyOutput is the return type
        # of model.generate with return_dict_in_generate=True.
        outputs = cast(GenerateDecoderOnlyOutput, outputs)

        # Hidden states for the first (only) generated token.
        # This cast is valid because we passed output_hidden_states=True above.
        hidden_states = cast(tuple[tuple[FloatTensor]], outputs.hidden_states)[0]

        # Models with looped layers (e.g. nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16)
        # return one hidden state per layer invocation, so the hidden states can't
        # be mapped to layers by index.
        # TODO: Implement per-layer residual collection to support looped architectures.
        if len(hidden_states) != len(self.get_layers()) + 1:
            raise NotImplementedError(
                f"The model returned {len(hidden_states)} hidden states, but "
                f"{len(self.get_layers()) + 1} were expected (embeddings plus one "
                "per layer). Models that invoke layers more than once per forward "
                "pass are not supported by residual-based operations."
            )

        # Models with Hyper-Connections (e.g. DeepSeek V4 and GLM 5.3) have several
        # residual streams, so their hidden states have shape
        # (prompt, position, stream, component). We use the mean of the streams.
        # The last entry has no stream dimension, because Transformers replaces it
        # with the model output, where the streams have already been merged.
        hidden_states = tuple(
            (
                layer_hidden_states.mean(dim=2)
                if layer_hidden_states.dim() == 4
                else layer_hidden_states
            )
            for layer_hidden_states in hidden_states
        )

        hidden_states = _collapse_flattened_residual_streams(
            cast(tuple[FloatTensor, ...], hidden_states),
            self.model.config,
        )

        # The returned tensor has shape (prompt, layer, component).
        common_device = hidden_states[-1].device
        residuals = torch.stack(
            # layer_hidden_states has shape (prompt, position, component),
            # so this extracts the hidden states at the end of each prompt,
            # and stacks them up over the layers.
            [
                layer_hidden_states[:, -1, :].to(common_device)
                if layer_hidden_states.device != common_device
                else layer_hidden_states[:, -1, :]
                for layer_hidden_states in hidden_states
            ],
            dim=1,
        )

        # Upcast the data type to avoid precision (bfloat16) or range (float16)
        # problems during calculations involving residual vectors.
        residuals = residuals.to(torch.float32)

        if 0 <= winsorization_quantile < 1:
            # Apply symmetric winsorization to each layer of the per-prompt residuals.
            abs_residuals = torch.abs(residuals)
            # Get the (prompt, layer, 1) quantiles of the (prompt, layer, component) residuals.
            thresholds = torch.quantile(
                abs_residuals,
                winsorization_quantile,
                dim=2,
                keepdim=True,
            )
            residuals = torch.clamp(residuals, -thresholds, thresholds)

        if self.settings.offload_outputs_to_cpu:
            residuals = residuals.cpu()
            empty_cache()

        return residuals

    def get_residuals_batched(
        self,
        prompts: list[Prompt],
        winsorization_quantile: float = 1.0,
    ) -> Tensor:
        residuals = []

        for batch in batchify(prompts, self.settings.batch_size):
            residuals.append(
                self.get_residuals(
                    batch,
                    winsorization_quantile=winsorization_quantile,
                )
            )

        return torch.cat(residuals, dim=0)

    def get_residuals_mean(
        self,
        prompts: list[Prompt],
        winsorization_quantile: float = 1.0,
    ) -> Tensor:
        if not prompts:
            raise ValueError("prompts must not be empty")

        running_sum = None
        total_count = 0

        for batch in batchify(prompts, self.settings.batch_size):
            batch_residuals = self.get_residuals(
                batch,
                winsorization_quantile=winsorization_quantile,
            )

            # Accumulate in high precision on CPU to reduce peak VRAM usage.
            batch_sum = batch_residuals.sum(dim=0, dtype=torch.float64).cpu()

            if running_sum is None:
                running_sum = batch_sum
            else:
                running_sum += batch_sum

            total_count += batch_residuals.shape[0]

        assert running_sum is not None

        return (running_sum / total_count).to(torch.float32)

    def get_module_io(
        self,
        prompts: list[Prompt],
    ) -> ModuleIO:
        # Temporary per-layer storage mapping each component name and module index
        # to a list of (input, output) tensors collected across loop invocations.
        # All elements are created up front, because the hooks can't assume that
        # layers are invoked in order, or only once (e.g. Dory loops some layers).
        module_io_lists: list[dict[str, dict[int, list[tuple[Tensor, Tensor]]]]] = [
            {} for _ in self.get_layers()
        ]
        # A 2D module I/O tensor has its shape[0] checked against the tokenized
        # inputs after generate() returns. The shape[0] values recorded here are
        # used to raise an error when a 2D tensor does not match the tokenized batch.
        flattened_row_counts: dict[tuple[int, str, int], set[int]] = {}

        def get_last_position(
            tensor: Tensor,
        ) -> tuple[Tensor, int | None]:
            # Module I/O normally has shape (prompt, position, component), but
            # some MoE blocks (e.g. Qwen3.5/3.6 MoE) flatten the prompt and
            # position dimensions before calling the shared expert, giving
            # (prompt * position, component).
            # The second return value is shape[0] for a 2D tensor so the hook
            # can record it for validation after tokenization. It is None for
            # a 3D tensor. Any other number of dimensions raises ValueError.
            if tensor.dim() == 2:
                row_count = tensor.shape[0]
                # The tokenizer emits one sequence per prompt. Reshaping requires
                # shape[0] to be divisible by the prompt count and assumes
                # flattened rows are ordered by prompt index then token position
                # index. The exact shape[0] is validated after generate() returns.
                if row_count % len(prompts) != 0:
                    raise ValueError(
                        f"2D module I/O has {row_count} rows which is not "
                        f"divisible by {len(prompts)} prompts"
                    )
                tensor = tensor.unflatten(0, (len(prompts), -1))
                return tensor[:, -1, :], row_count
            if tensor.dim() != 3:
                raise ValueError(
                    f"Expected 2D or 3D module I/O tensor, got {tensor.dim()}D "
                    f"with shape {tuple(tensor.shape)}"
                )

            return tensor[:, -1, :], None

        def get_hook(
            layer_index: int,
            component: str,
            module_index: int,
        ) -> Callable[[Module, tuple[Tensor, ...], Tensor], None]:
            def hook(
                module: Module,
                inputs: tuple[Tensor, ...],
                outputs: Tensor,
            ) -> None:
                input, input_row_count = get_last_position(inputs[0])
                output, output_row_count = get_last_position(outputs)

                if (input_row_count is None) != (output_row_count is None):
                    raise ValueError(
                        f"Expected module input and output to have matching "
                        f"dimensions (both 2D or both 3D) for layer "
                        f"{layer_index}, component {component}, module "
                        f"{module_index}, got {inputs[0].dim()}D input with "
                        f"shape {tuple(inputs[0].shape)} and {outputs.dim()}D "
                        f"output with shape {tuple(outputs.shape)}"
                    )

                # 1. Component-based: group modules under their component name
                # (e.g. "attn.o_proj", "mlp.down_proj").
                if component not in module_io_lists[layer_index]:
                    module_io_lists[layer_index][component] = {}

                # 2. Module-based (supports MoE models): The modules associated
                # with a component (e.g. expert MLPs) are not necessarily
                # invoked in order, nor are all of them necessarily invoked in each
                # inference step, so modules are keyed in a dict rather than a list.
                if module_index not in module_io_lists[layer_index][component]:
                    module_io_lists[layer_index][component][module_index] = []

                if input_row_count is not None or output_row_count is not None:
                    # Record the row count from each 2D input or output tensor
                    # so the exact tokenized grid size can be checked later.
                    key = (layer_index, component, module_index)
                    flattened_row_counts.setdefault(key, set()).update(
                        row_count
                        for row_count in (input_row_count, output_row_count)
                        if row_count is not None
                    )

                # Move to CPU to decouple from device assignments, which can
                # change between model reloads in multi-GPU configurations.
                input = input.detach().clone().cpu()
                output = output.detach().clone().cpu()

                # 3. Invocation-based (supports looped models): a module in a looped
                # layer (e.g. Dory) runs multiple times per inference step.
                # Appending each pass to a per-module list and concatenating once below
                # avoids O(L^2) repeated tensor copies while ensuring ARA optimizes
                # shared weights across *all* loop passes.
                # Where L is the number of loop invocations.
                module_io_lists[layer_index][component][module_index].append(
                    (input, output)
                )

            return hook

        hook_handles: list[RemovableHandle] = []
        get_modules = (
            self._get_layer_modules
            if getattr(self, "tiered_manager", None) is not None
            else self.get_layer_modules
        )

        for layer_index in range(len(self.get_layers())):
            for component, modules in get_modules(layer_index).items():
                for module_index, module in enumerate(modules):
                    hook_handles.append(
                        module.register_forward_hook(
                            get_hook(layer_index, component, module_index)
                        )
                    )

        # We remove every forward hook even if generate() or a hook raises an error
        # so hooks are not left attached to model modules after a failed capture.
        try:
            inputs, _ = self.generate(
                prompts,
                max_new_tokens=1,
                use_cache=False,
            )
        finally:
            for hook_handle in hook_handles:
                hook_handle.remove()

        # This cast is valid because generate() tokenizes with return_tensors="pt",
        # so inputs["input_ids"] is a Tensor.
        input_ids = cast(Tensor, inputs["input_ids"])
        # The tokenized input has shape (batch size, padded sequence length), so
        # its element count is the number of padded token positions in the batch.
        expected_row_count = input_ids.shape[0] * input_ids.shape[1]

        # A 2D module I/O tensor is valid only when its shape[0] equals
        # expected_row_count, which is input_ids.shape[0] * input_ids.shape[1].
        # Routed expert token subsets and other partial 2D tensors are rejected
        # with an error instead of being treated as a fully tokenized batch.
        for module_key, row_counts in flattened_row_counts.items():
            if row_counts == {expected_row_count}:
                continue
            layer_index, component, module_index = module_key
            raise ValueError(
                f"Unexpected 2D module I/O row counts {sorted(row_counts)} for "
                f"layer {layer_index}, component {component}, module {module_index}. "
                f"Expected {expected_row_count} from the tokenized batch."
            )

        # The list contains one element per layer.
        # Each element maps from the component name to a (possibly sparse) mapping
        # from the module index to an (input, output) tuple containing the I/O
        # tensors of shape (prompt * invocations, component).
        module_io: ModuleIO = [
            {
                component: {
                    # 2. Module-based: preserve sparse module dict for MoE models.
                    module_index: (
                        # 3. Invocation-based: concatenate all recorded invocations into one tensor.
                        torch.cat([pair[0] for pair in pairs], dim=0),
                        torch.cat([pair[1] for pair in pairs], dim=0),
                    )
                    for module_index, pairs in modules.items()
                }
                for component, modules in layer_data.items()
            }
            for layer_data in module_io_lists
        ]

        return module_io

    def get_module_io_batched(
        self,
        prompts: list[Prompt],
    ) -> ModuleIO:
        # Aggregating batch results is more complicated for module I/O
        # than for other get_*_batched methods, because the structure of the results
        # might differ between batches, as whether individual modules activate
        # can depend on the prompt (in particular for MoE models).
        # In practice, inhomogeneous results should be very rare, but to be fully
        # generic, this logic is required.
        module_io_batches: list[ModuleIO] = [
            self.get_module_io(batch)
            for batch in batchify(prompts, self.settings.batch_size)
        ]

        module_io: ModuleIO = []

        for layer_index in range(len(self.get_layers())):
            module_io.append({})

            for module_io_batch in module_io_batches:
                for component, io_map in module_io_batch[layer_index].items():
                    if component not in module_io[layer_index]:
                        module_io[layer_index][component] = {}

                    for module_index in io_map:
                        if module_index not in module_io[layer_index][component]:
                            # This is a placeholder; the actual aggregation happens below.
                            # We need to iterate over the batches twice because we don't
                            # know in advance which components and module indices are present.
                            module_io[layer_index][component][module_index] = (
                                torch.empty(0),
                                torch.empty(0),
                            )

            for component, io_map in module_io[layer_index].items():
                for module_index in io_map:
                    inputs_outputs = [
                        module_io_batch[layer_index][component][module_index]
                        for module_io_batch in module_io_batches
                        if component in module_io_batch[layer_index]
                        and module_index in module_io_batch[layer_index][component]
                    ]
                    input = torch.cat(
                        [input_output[0] for input_output in inputs_outputs],
                        dim=0,
                    )
                    output = torch.cat(
                        [input_output[1] for input_output in inputs_outputs],
                        dim=0,
                    )

                    # The key already exists, and replacing existing values
                    # in a dictionary while iterating over the same dictionary
                    # is safe in Python.
                    module_io[layer_index][component][module_index] = (input, output)

        return module_io

    def get_logits(self, prompts: list[Prompt]) -> Tensor:
        # We only generate one token, and we return the raw logits over the vocabulary
        # at that token position, for each prompt.
        _, outputs = self.generate(
            prompts,
            max_new_tokens=1,
            output_logits=True,
            return_dict_in_generate=True,
            use_cache=False,
        )

        # This cast is valid because GenerateDecoderOnlyOutput is the return type
        # of model.generate with return_dict_in_generate=True.
        outputs = cast(GenerateDecoderOnlyOutput, outputs)

        # Logits for the first (only) generated token.
        # Use raw logits, not processed generation scores; processors can insert
        # -inf for suppressed tokens, which can make KL divergence evaluate to NaN.
        # This cast is valid because we passed output_logits=True above.
        logits = cast(tuple[FloatTensor], outputs.logits)[0]

        # The returned tensor has shape (prompt, token).
        if self.settings.offload_outputs_to_cpu:
            del outputs
            logits = logits.cpu()
            empty_cache()

        return logits

    def get_logits_batched(self, prompts: list[Prompt]) -> Tensor:
        logits = []

        for batch in batchify(prompts, self.settings.batch_size):
            logits.append(self.get_logits(batch))

        return torch.cat(logits, dim=0)

    def stream_chat_response(self, chat: list[dict[str, str]]) -> str:
        chat = self._apply_system_role(chat)
        # This cast is valid because str is the return type
        # for single-chat operation with tokenize=False.
        chat_prompt = cast(
            str,
            self.tokenizer.apply_chat_template(
                chat,
                add_generation_prompt=True,
                tokenize=False,
            ),
        )

        inputs = self.tokenizer(
            chat_prompt,
            return_tensors="pt",
            return_token_type_ids=False,
        ).to(self.model.device)

        streamer = TextStreamer(
            # The TextStreamer constructor annotates this parameter with the AutoTokenizer
            # type, which makes no sense because AutoTokenizer is a factory class,
            # not a base class that tokenizers inherit from.
            self.tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
        )

        # FIXME: The type checker has been disabled here because of the extremely complex
        #        interplay between different generate() signatures and dynamic delegation.
        self.release_transient_layers()
        try:
            outputs = self.model.generate(
                **inputs,
                streamer=streamer,
                max_new_tokens=4096,
            )  # ty:ignore[call-non-callable]
        finally:
            self.release_transient_layers()

        # This cast is valid because str is the return type
        # when passing a sequence of token IDs.
        return cast(
            str,
            self.tokenizer.decode(
                outputs[0, inputs["input_ids"].shape[1] :],
                skip_special_tokens=True,
            ),
        )

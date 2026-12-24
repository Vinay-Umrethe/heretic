# SPDX-License-Identifier: AGPL-3.0-or-later

import tempfile
import unittest
from pathlib import Path
from typing import cast

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import HrmTextConfig, HrmTextForCausalLM, PreTrainedTokenizerFast
from transformers.generation import GenerateDecoderOnlyOutput

from heretic.config import InitOnlySettings
from heretic.model import Model
from heretic.utils import Prompt


class HrmTextTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name)
        vocab = ["[PAD]", "[UNK]", "[BOS]", "red", "white", "blue", "answer"]
        backend = Tokenizer(WordLevel(dict(zip(vocab, range(len(vocab)))), "[UNK]"))
        backend.pre_tokenizer = Whitespace()
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=backend,
            bos_token="[BOS]",
            pad_token="[PAD]",
            unk_token="[UNK]",
            chat_template=(
                "{{ bos_token }} {% for message in messages %}{{ message.content }} {% endfor %}"
            ),
        )
        tokenizer.save_pretrained(path)
        HrmTextForCausalLM(
            HrmTextConfig(
                vocab_size=len(vocab),
                hidden_size=16,
                intermediate_size=24,
                num_hidden_layers=2,
                num_attention_heads=2,
                head_dim=8,
                H_cycles=2,
                L_cycles=3,
                pad_token_id=0,
                bos_token_id=2,
            )
        ).save_pretrained(path)
        self.model = Model(
            InitOnlySettings(
                model=str(path),
                batch_size=1,
                device_map="cpu",
                dtypes=["float32"],
                response_prefix="",
                offload_outputs_to_cpu=True,
            )
        )
        self.prompts = [Prompt("", "red"), Prompt("", "blue white")]

    def test_prefix_attention_in_prefill_and_decoding(self):
        inputs, cached = self.model.generate(
            self.prompts,
            min_new_tokens=3,
            max_new_tokens=3,
            output_logits=True,
            return_dict_in_generate=True,
        )
        self.assertEqual(inputs["token_type_ids"].tolist(), [[0, 1, 1], [1, 1, 1]])
        self.assertEqual(inputs["input_ids"].tolist(), [[0, 2, 3], [2, 5, 4]])
        _, uncached = self.model.generate(
            self.prompts,
            min_new_tokens=3,
            max_new_tokens=3,
            use_cache=False,
            output_logits=True,
            return_dict_in_generate=True,
        )
        for first, second in zip(
            cast(GenerateDecoderOnlyOutput, cached).logits or (),
            cast(GenerateDecoderOnlyOutput, uncached).logits or (),
            strict=True,
        ):
            torch.testing.assert_close(first, second, atol=1e-5, rtol=1e-4)
        self.model.settings.response_prefix = "answer"
        inputs, _ = self.model.generate(self.prompts, max_new_tokens=1)
        self.assertEqual(
            inputs["token_type_ids"].tolist(), [[0, 1, 1, 0], [1, 1, 1, 0]]
        )

    def test_plain_text_and_causal_config(self):
        self.model.tokenizer.chat_template = None
        self.model.model.config.prefix_lm = False
        inputs, _ = self.model.generate(self.prompts, max_new_tokens=1)
        self.assertEqual(inputs["input_ids"].tolist(), [[0, 3], [5, 4]])
        self.assertNotIn("token_type_ids", inputs)

    def test_residuals_are_rejected(self):
        # 2 H cycles of 3 L visits and 1 H visit, 2 layers each, plus the embeddings.
        with self.assertRaisesRegex(
            NotImplementedError, "17 hidden states, but 5 were expected"
        ):
            self.model.get_residuals(self.prompts)

    def test_visit_pairs_and_adapter_targets(self):
        model = self.model
        layers = list(model.get_layers())
        io = model.get_module_io(self.prompts)
        for index, visits in enumerate((2, 2, 6, 6)):
            for name, modules in model.get_layer_modules(index).items():
                inputs, outputs = io[index][name][0]
                self.assertEqual(len(inputs), 2 * visits)
                torch.testing.assert_close(modules[0](inputs), outputs)
        baseline = model.get_logits(self.prompts)
        model.apply_lora(2)
        self.assertEqual(
            set(model.peft_config.target_modules or ()),
            {
                f"model.{stack}.layers.{index}.{component}"
                for stack in ("L_module", "H_module")
                for index in range(2)
                for component in ("self_attn.o_proj", "mlp.down_proj")
            },
        )
        self.assertEqual(list(model.get_layers()), layers)
        torch.testing.assert_close(model.get_logits(self.prompts), baseline)
        self.assertTrue(model.reset_model())
        model.get_merged_model()
        self.assertFalse(model.reset_model())
        torch.testing.assert_close(model.get_logits(self.prompts), baseline)

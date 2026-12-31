#
# SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

import torch
from logits_processor_zoo.transformers import PreventHallucinationLogitsProcessor

PHRASE_TOKENS = [5, 6]
CONFIDENT_TOKEN = 1


class DummyTokenizer:
    eos_token_id = 0

    def encode(self, text, add_special_tokens=False):
        return list(PHRASE_TOKENS)


def make_scores(confident):
    scores = torch.arange(10, dtype=torch.float32) * 0.01  # nearly uniform, max probability is ~0.1
    if confident:
        scores[CONFIDENT_TOKEN] = 20.0
    return scores


def generate(processor, patterns):
    """Greedy decoding with one pattern per batch row, "C" for a confident step and "U" for an unsure one."""
    input_ids = torch.ones((len(patterns), 1), dtype=torch.long)
    for step in zip(*patterns):
        scores = torch.stack([make_scores(s == "C") for s in step])
        next_tokens = processor(input_ids, scores).argmax(dim=-1, keepdim=True)
        input_ids = torch.cat([input_ids, next_tokens], dim=1)
    return input_ids[:, 1:].tolist()


def test_confident_token_resets_low_confidence_count():
    processor = PreventHallucinationLogitsProcessor(DummyTokenizer(), batch_size=1, tolerate=1)
    output, = generate(processor, ["UCCCUCUC"])
    assert not set(PHRASE_TOKENS) & set(output)


def test_consecutive_low_confidence_tokens_trigger_phrase():
    processor = PreventHallucinationLogitsProcessor(DummyTokenizer(), batch_size=1, tolerate=1)
    output, = generate(processor, ["CUUCC"])
    assert output[2:4] == PHRASE_TOKENS  # the phrase is completed even though the model is confident again
    assert output[4] == CONFIDENT_TOKEN


def test_low_confidence_count_is_tracked_per_batch_row():
    processor = PreventHallucinationLogitsProcessor(DummyTokenizer(), batch_size=2, tolerate=1)
    scattered, consecutive = generate(processor, ["UCUCC", "CUUCC"])
    assert not set(PHRASE_TOKENS) & set(scattered)
    assert consecutive[2:4] == PHRASE_TOKENS


def test_gen_length_logits_processor(llm_runner):
    example_prompts = ["Please describe what macaques are.", "Tell me a story about a kid lost in forest."]

    logits_processors = [PreventHallucinationLogitsProcessor(llm_runner.tokenizer, batch_size=2, minp=0.99, tolerate=2)]
    processed_gen_output = llm_runner.generate_response(example_prompts, logits_processors)

    assert all(["I don't know" in out for out in processed_gen_output])

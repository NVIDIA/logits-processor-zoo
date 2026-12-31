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
from logits_processor_zoo.vllm import PreventHallucinationLogitsProcessor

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


def generate(processor, pattern):
    """Greedy decoding, "C" for a confident step and "U" for an unsure one."""
    output = []
    for step in pattern:
        scores = processor([1], output, make_scores(step == "C"))
        output.append(scores.argmax().item())
    return output


def test_confident_token_resets_low_confidence_count():
    processor = PreventHallucinationLogitsProcessor(DummyTokenizer(), tolerate=1)
    output = generate(processor, "UCCCUCUC")
    assert not set(PHRASE_TOKENS) & set(output)


def test_consecutive_low_confidence_tokens_trigger_phrase():
    processor = PreventHallucinationLogitsProcessor(DummyTokenizer(), tolerate=1)
    output = generate(processor, "CUUCC")
    assert output[2:4] == PHRASE_TOKENS  # the phrase is completed even though the model is confident again
    assert output[4] == CONFIDENT_TOKEN

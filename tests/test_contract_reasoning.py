# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 gpu-lab contributors
"""A reasoning model's chat reply is in reasoning_content while it thinks: that is an answer, an empty message is not
(2026-11-18: a 27B reasoning model on radiance 2.1.0 failed `chat` with content empty and the thinking elsewhere)."""
from __future__ import annotations

import pytest

from gpu_lab.contract.engine import checks_features as features


class _Client:
    def __init__(self, resp):
        self.resp = resp

    def post_json(self, path, body):
        return self.resp


class _Env:
    def __init__(self, message):
        self.client = _Client({"choices": [{"index": 0, "message": message, "finish_reason": "length"}]})

    def chat_body(self, messages, max_tokens, stream=False, **extra):
        return {"messages": messages, "max_tokens": max_tokens}


def test_chat_answered_inside_reasoning_content_passes():
    got = features.chat(_Env({"role": "assistant", "content": "", "reasoning_content": "The user wants a greeting"}))
    assert got == {"text": "", "reasoning": "The user wants a greeting"}


def test_chat_with_nothing_generated_fails_naming_both_fields():
    with pytest.raises(features.Verdict, match="empty chat content and no reasoning_content"):
        features.chat(_Env({"role": "assistant", "content": ""}))

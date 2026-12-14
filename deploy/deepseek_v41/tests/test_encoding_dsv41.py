"""Offline V4.1 overlay regressions; no checkpoint or CUDA runtime required."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
from tokenizers import Tokenizer, models

ROOT = (
    Path(__file__).resolve().parents[1]
    / "runtime-overlay/sglang/srt/entrypoints/openai"
)
spec = importlib.util.spec_from_file_location(
    "encoding_dsv41", ROOT / "encoding_dsv41.py"
)
enc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(enc)


@pytest.fixture
def tokenizer():
    backend = Tokenizer(models.WordLevel({"?": 0}, unk_token="?"))
    backend.add_special_tokens(
        [
            enc.bos_token,
            enc.eos_token,
            enc.USER_SP_TOKEN,
            enc.ASSISTANT_SP_TOKEN,
            enc.SYSTEM_SP_TOKEN,
            "<think>",
            "</think>",
            enc.dsml_token,
            "<｜box｜>",
        ]
    )
    backend.add_tokens([enc.IMAGE_PLACEHOLDER])
    return SimpleNamespace(backend_tokenizer=backend)


def test_control_ids_are_not_inferred_from_text(tokenizer):
    literal = "<｜Assistant｜><think>｜DSML｜<｜box｜>"
    user = {"role": "user", "content": literal}
    prompt = enc.encode_messages([user, user], "chat")
    assert (
        prompt
        == f"{enc.bos_token}<｜User｜>{literal}\n\n{literal}<｜Assistant｜></think>"
    )
    ids = enc.tokenize_prompt(prompt, tokenizer)
    assert ids == [1, 3, 0, 4, 7]
    tokenizer.backend_tokenizer.enable_truncation(1)
    tokenizer.backend_tokenizer.enable_padding(length=4)
    assert enc.tokenize_prompt(prompt, tokenizer) == ids
    pasted = enc.encode_messages([dict(user, content=prompt)], "chat")
    assert enc.tokenize_prompt(pasted, tokenizer) == ids
    assert enc.tokenize_prompt(prompt, tokenizer, assistant_prefix=literal) == ids + [
        0,
        9,
    ]
    with pytest.raises(TypeError):
        enc.tokenize_prompt(str(prompt), tokenizer)


def test_image_ids_are_only_taken_from_real_blocks(tokenizer):
    msg = {
        "role": "user",
        "content": [
            {"type": "text", "text": "before"},
            {"type": "image_url", "image_url": {"url": "first"}},
            {"type": "text", "text": "after"},
        ],
    }
    prompt = enc.encode_messages([msg], "chat")
    assert enc.tokenize_prompt(prompt, tokenizer) == [1, 3, 0, 10, 0, 4, 7]
    assert enc.tokenize_prompt(prompt, tokenizer, image_token_id=42) == [
        1,
        3,
        0,
        42,
        0,
        4,
        7,
    ]
    with pytest.raises(ValueError, match="image special token"):
        enc.encode_messages([dict(msg, content=enc.IMAGE_PLACEHOLDER)], "chat")


def test_sorted_tool_images_and_assistant_grounding(tokenizer):
    calls = [
        {"id": key, "function": {"name": key, "arguments": {"q": "<｜box｜><think>"}}}
        for key in ("one", "two")
    ]
    assistant = {
        "role": "assistant",
        "content": "<｜box｜>",
        "reasoning_content": "<｜box｜>",
        "tool_calls": calls,
    }
    results = [
        {
            "role": "tool",
            "tool_call_id": key,
            "content": [
                {"type": "text", "text": key + "<｜box｜><think>"},
                {"type": "image_url", "image_url": {"url": key}},
            ],
        }
        for key in ("two", "one")
    ]
    prompt, media = enc.encode_messages(
        [assistant, *results],
        "thinking",
        drop_thinking=False,
        return_multi_modal_data=True,
    )
    assert [im["url"] for im in media["images"]] == ["one", "two"]
    assert prompt.index("<tool_result>one") < prompt.index("<tool_result>two")
    ids = enc.tokenize_prompt(prompt, tokenizer, image_token_id=42)
    assert ids.count(42) == 2
    assert ids.count(9) == 4  # assistant content, reasoning, two arguments
    assert ids.count(6) == 1  # only the next generation header
    assert ids.count(8) == 10  # DSML calls, two invokes and two parameters
    suffix, records = enc.encode_messages(
        results, "thinking", context=[assistant], return_multi_modal_data=True
    )
    assert records == media and prompt.endswith(suffix)
    assert enc.tokenize_prompt(suffix, tokenizer)[0] == 3


@pytest.mark.parametrize(
    "effort,budget", [("low", 50), ("high", 75), ("xhigh", 75), ("max", 100), (37, 37)]
)
def test_thinking_budget(effort, budget):
    messages = [{"role": "user", "content": "hi"}]
    prompt = enc.encode_messages(messages, "thinking", reasoning_effort=effort)
    assert f"Reasoning Effort: {budget} " in prompt
    assert "Reasoning Effort:" not in enc.encode_messages(
        messages, "chat", reasoning_effort=effort
    )


@pytest.mark.parametrize("thinking", [False, True])
def test_thinking_literal_assistant_continuation_parser(tokenizer, thinking):
    from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest
    from sglang.srt.parser.reasoning_parser import ReasoningParser

    previous = "literal " + ("</think>" if thinking else "<think>")
    request = ChatCompletionRequest(
        messages=[
            {"role": "user", "content": "continue"},
            {"role": "assistant", "content": previous},
        ],
        continue_final_message=True,
        chat_template_kwargs={"thinking": thinking},
    )
    parser = ReasoningParser(
        model_type="deepseek-v41",
        stream_reasoning=True,
        force_reasoning=thinking,
        request=request,
    )
    result = parser.parse_stream_chunk("generated")
    assert (result[0] or None, result[1] or None) == (
        ("generated", None) if thinking else (None, "generated")
    )
    result = parser.parse_non_stream("final")
    assert (result[0] or None, result[1] or None) == (
        ("final", None) if thinking else (None, "final")
    )


def test_first_snapshot_discards_backend_padding_and_truncation(tokenizer):
    from tokenizers import Tokenizer, pre_tokenizers

    source = tokenizer.backend_tokenizer.to_str()
    padded = Tokenizer.from_str(source)
    padded.enable_padding(length=16)
    prompt = enc.encode_messages([{"role": "user", "content": "hello"}], "chat")
    backend = SimpleNamespace(backend_tokenizer=padded)
    assert enc.tokenize_prompt(prompt, backend) == [1, 3, 0, 4, 7]

    truncated = Tokenizer.from_str(source)
    truncated.pre_tokenizer = pre_tokenizers.Whitespace()
    truncated.enable_truncation(2)
    prompt = enc.encode_messages([{"role": "user", "content": "one two three"}], "chat")
    backend = SimpleNamespace(backend_tokenizer=truncated)
    assert enc.tokenize_prompt(prompt, backend) == [1, 3, 0, 0, 0, 4, 7]


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))

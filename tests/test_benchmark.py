"""Decode accounting on recorded-format SSE data, without inference."""

import io
import json
import unittest

from benchmark import _decode, _matches_call, _sample


class Stream:
    def __init__(self, usage, metrics=None):
        self.usage = usage
        self.metrics = metrics

    def request(self, path, body):
        events = [
            {"choices": [{"delta": {"content": "ok"}}]},
            {"choices": [{"finish_reason": "stop"}]},
            {"usage": self.usage, "metrics": self.metrics},
        ]
        data = ''.join(f'data: {json.dumps(event)}\n\n' for event in events) + 'data: [DONE]\n\n'
        return io.BytesIO(data.encode())


class DecodeAccountingTest(unittest.TestCase):
    def test_first_native_emission_can_have_several_tokens(self):
        stats = {"cycles": 3, "accepted_draft_tokens": 9, "drafted_tokens": 17}
        stream = Stream({"completion_tokens": 12, "prompt_tokens": 350}, {
            "decode": {"tokens": 8}, "request_latency": {"first_token_to_done_ms": 50},
            "speculation": stats,
        })
        *_, decoded, seconds, speculation = _sample(stream, "model", "request", 32)
        self.assertEqual((decoded, seconds), (8, .05))
        self.assertEqual(speculation, stats)

    def test_omlx_rate_needs_no_speculation_metrics(self):
        stream = Stream({"completion_tokens": 12, "prompt_tokens": 350, "generation_tokens_per_second": 120})
        *_, decoded, seconds, speculation = _sample(stream, "model", "request", 32)
        self.assertEqual((decoded, seconds), (12, .1))
        self.assertIsNone(speculation)

    def test_nonstreaming_tool_request_cannot_use_time_including_prefill(self):
        with self.assertRaisesRegex(RuntimeError, "decode timing"):
            _decode({"completion_tokens": 15}, {}, {})


class ToolCallTest(unittest.TestCase):
    def test_exact_arguments_and_complete_single_call(self):
        expected = {"needle": "API", "case_sensitive": True}
        call = {"function": {"name": "find_text", "arguments": '{"case_sensitive":true,"needle":"API"}'}}
        choice = {"message": {"tool_calls": [call]}, "finish_reason": "tool_calls"}
        self.assertTrue(_matches_call(choice, "find_text", expected))
        self.assertFalse(_matches_call(choice, "find_symbol", expected))
        self.assertFalse(_matches_call(dict(choice, finish_reason="length"), "find_text", expected))
        self.assertFalse(_matches_call(dict(choice, message={"tool_calls": [call, call]}), "find_text", expected))
        for bad in ('{"needle":', '{"needle":"API","case_sensitive":1}',
                    '{"needle":"API","case_sensitive":true,"root":"/"}'):
            call["function"]["arguments"] = bad
            self.assertFalse(_matches_call(choice, "find_text", expected))

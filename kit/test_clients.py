import io
import unittest
from unittest.mock import patch

import bench
import quality


class Clients(unittest.TestCase):
    def test_stream(self):
        stream = (b'data: {"choices":[{"text":"hello"}]}\n'
                  b'data: {"choices":[],"usage":{"completion_tokens":2,"prompt_tokens":3}}\n'
                  b'data: [DONE]\n')
        with patch.object(bench, "post", side_effect=lambda *_: io.BytesIO(stream)):
            row = bench.cell("http://test", "4:2:3", 2)
            self.assertEqual(row["in_tokens_mean"], 3)
            self.assertGreater(row["output_tok_s"], 0)
            with self.assertRaises(ValueError):
                bench.cell("http://test", "4:1:1", 3)

    def test_incomplete(self):
        with patch.object(bench, "post", return_value=io.BytesIO()):
            with self.assertRaises(ValueError):
                bench.request("http://test", "hello", 2)

    def test_final_answer(self):
        for reason, passed in [("stop", True), ("length", False)]:
            reply = {"message": {"content": "Answer: 1,200"}, "finish_reason": reason}
            data = quality.json.dumps({"choices": [reply]}).encode()
            with patch.object(quality, "post", return_value=io.BytesIO(data)):
                row = quality.score("http://test", {"question": "sum", "answer": "#### 1200"})
                self.assertEqual(row["ok"], passed)

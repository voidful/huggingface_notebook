import json
import math
from pathlib import Path
import tempfile
import unittest

from rescore import rank_candidates, read_candidates, rerank


class RankingTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).parent / "examples"
        self.rows = list(read_candidates(root / "candidates.jsonl"))
        self.replay = json.loads((root / "bert-scores.json").read_text(encoding="utf-8"))

    def test_zero_preserves_acoustic_winner(self):
        for result in rerank(self.rows, 0, replay=self.replay):
            self.assertEqual(result["baseline"], result["selected"])

    def test_replay_and_live_use_same_computation(self):
        for row in self.rows:
            data = self.replay[row["id"]]
            lookup = dict(zip(data["texts"], data["scores"]))
            a = list(rerank([row], .2, replay=self.replay))
            b = list(rerank([row], .2, scorer=lookup.__getitem__))
            self.assertEqual(a, b)
        self.assertEqual(a[0]["selected"], "the library opens at nine")

    def test_replay_cannot_score_changed_text(self):
        self.rows[0]["candidates"][0]["text"] = "another transcript"
        with self.assertRaisesRegex(ValueError, "same candidate texts"):
            list(rerank(self.rows, .2, replay=self.replay))

    def test_tie_keeps_input_order(self):
        pair = [{"text": "z", "asr_score": -1}, {"text": "a", "asr_score": -1}]
        self.assertEqual(rank_candidates(pair, [-2, -2], 1)[0]["text"], "z")

    def test_invalid_scores_or_weights(self):
        for scores, weight in [([0], 1), ([1, 2], -1), ([0, math.nan], 0), ([1, 2], math.inf)]:
            with self.assertRaises(ValueError):
                rank_candidates(self.rows[0]["candidates"], scores, weight)

    def test_invalid_inputs_fail_at_line(self):
        row = self.rows[0]
        pair = row["candidates"]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.jsonl"
            for bad in [row, {}, {"id": "x", "candidates": pair[:1]},
                        {"id": "x", "candidates": pair[:1] * 2},
                        {"id": "x", "candidates": pair + [{"text": "extra", "asr_score": True}]}]:
                path.write_text(json.dumps(row) + "\n" + json.dumps(bad), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "line 2"):
                    list(read_candidates(path))


if __name__ == "__main__":
    unittest.main()

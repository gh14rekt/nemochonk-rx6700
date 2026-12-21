"""Visible guest checks; the supervisor independently checks the final artifact."""
import json
from pathlib import Path
import unittest
import app


class PublicExamples(unittest.TestCase):
    def test_examples(self):
        for case in json.loads(Path("examples.json").read_text()):
            with self.subTest(request=case["request"]):
                self.assertEqual(app.solve(case["request"]), case["expected"])


if __name__ == "__main__":
    unittest.main()

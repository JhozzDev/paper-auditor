import unittest
import pandas as pd
from pathlib import Path
from stage2_verifier import numeric_value, close_enough, verify_claim


class NumericVerifierTests(unittest.TestCase):
    def test_numeric_parser(self):
        self.assertEqual(numeric_value("P = 0.49"), 0.49)
        self.assertEqual(numeric_value("0.900*"), 0.9)
        self.assertEqual(numeric_value("≤2.6%"), 2.6)

    def test_tolerance(self):
        self.assertTrue(close_enough(0.900, 0.9004, 0.001))
        self.assertFalse(close_enough(0.900, 0.902, 0.001))

    def test_same_row_match(self):
        claim = {
            "id": "C5",
            "statement": "C statistic without and with genotype score; P value",
            "values": [
                {"role": "estimate", "value": "0.900", "context": "without score"},
                {"role": "estimate", "value": "0.901", "context": "with score"},
                {"role": "p_value", "value": "0.49", "context": "comparison"},
            ],
        }
        df = pd.DataFrame([{
            "model": "Clinical model",
            "c_without_score": 0.900,
            "c_with_score": 0.901,
            "p_value": 0.49,
        }])
        result = verify_claim(claim, [(Path("table.csv"), df)], Path("."), 0.001)
        self.assertEqual(result["status"], "passed")

    def test_values_split_across_rows_not_passed(self):
        claim = {
            "id": "C5",
            "statement": "C statistic",
            "values": [
                {"role": "estimate", "value": "0.900"},
                {"role": "estimate", "value": "0.901"},
            ],
        }
        df = pd.DataFrame([
            {"metric": "without", "value": 0.900},
            {"metric": "with", "value": 0.901},
        ])
        result = verify_claim(claim, [(Path("table.csv"), df)], Path("."), 0.001)
        self.assertEqual(result["status"], "not_comparable")


if __name__ == "__main__":
    unittest.main()

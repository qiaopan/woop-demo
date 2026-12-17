"""Feedback report: model labels are checked, and the counting is plain code."""
import unittest

from app.feedback import accuracy, check, top_problems


class Feedback(unittest.TestCase):
    def test_made_up_labels_and_quotes_are_replaced(self):
        row = {"id": "C1", "week": 1, "text": "No sauce in the box."}
        r = check(row, {"category": "aliens", "recipe": "Pizza", "quote": "The sauce exploded"}, ["Laksa"])
        self.assertEqual((r["category"], r["recipe"], r["quote"]), ("other", None, "No sauce in the box."))

    def test_top_problems_ignores_praise(self):
        rows = [{"week": 2, "category": c, "recipe": None, "quote": ""} for c in ("praise", "praise", "billing")]
        self.assertEqual([p["name"] for p in top_problems(rows, 2)], ["Billing"])

    def test_accuracy(self):
        rows = [{"id": "1", "category": "taste", "recipe": None}, {"id": "2", "category": "billing", "recipe": None}]
        gold = [{"id": "1", "category": "taste", "recipe": None}, {"id": "2", "category": "other", "recipe": None}]
        self.assertEqual(accuracy(rows, gold)["category"], 1)


if __name__ == "__main__":
    unittest.main()

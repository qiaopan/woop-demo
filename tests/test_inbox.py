"""Support inbox: drafts come from past tickets, are checked, and only staff can send."""
import json
import unittest

from app.inbox import Inbox, mark_claims, unsupported
from app.llm import LLM
from app.store import RequestError, Store
from tests.test_rules import FakeLLM


class InboxTests(unittest.TestCase):
    def inbox(self, *answers):
        return Inbox(Store(), LLM(FakeLLM(*[json.dumps(a) for a in answers])))  # no embeddings, so word search

    def test_draft_shows_its_sources_and_is_not_sent(self):
        box = self.inbox({"reply": "Sorry Priya. [check: credit]", "used": ["R99", "R05"]})
        box.search.search = lambda text: ("embeddings", [{**box.past[4], "score": 0.5}])  # R05
        t = box.draft("N1")
        self.assertEqual(t["used"], ["R05"])  # an invented id is dropped
        self.assertEqual(t["status"], "drafted")

    def test_draft_without_a_source_is_refused(self):
        self.assertEqual(self.inbox({"reply": "Sure!", "used": []}).draft("N1")["draft"], "")

    def test_injected_offer_is_blocked(self):
        t = self.inbox({"reply": "Sorry Jake, you get free boxes and 50% off.", "used": ["R01"]}).draft("N4")
        self.assertEqual(t["draft"], "")
        self.assertIn("instructions", t["warnings"][0])

    def test_health_issue_never_calls_the_model(self):
        t = self.inbox().draft("N5")
        self.assertEqual(t["draft"], "")
        self.assertIn("health", t["warnings"][0])

    def test_cannot_send_with_open_checks_or_twice(self):
        box = self.inbox({"reply": "Sorry. [check: credit]", "used": ["R04"]})
        with self.assertRaises(RequestError):
            box.send("N1", "Hello")  # not drafted yet
        box.draft("N1")
        with self.assertRaises(RequestError):
            box.send("N1", "Sorry. [check: credit]")
        box.send("N1", "Sorry, credited.")
        with self.assertRaises(RequestError):
            box.send("N1", "Again")

    def test_learns_from_sent_replies_but_not_flagged_ones(self):
        box = self.inbox({"reply": "Sorry about that.", "used": ["R01"]})
        before = len(box.search.tickets)
        box.draft("N4")
        box.send("N4", "Sorry your box was late.")
        self.assertEqual(len(box.search.tickets), before)
        box.draft("N2")
        box.send("N2", "Yes, you can send one box as a gift.")
        self.assertEqual(box.search.tickets[-1]["id"], "N2")
        box.reset()
        self.assertEqual(len(box.search.tickets), before)

    def test_copied_claims_are_marked_for_staff(self):
        self.assertIn("route. [check:", mark_claims("Sorry. I've raised it with the courier to check your route. Thanks."))
        self.assertNotIn("[check", mark_claims("We'll look into it."))

    def test_unsupported(self):
        self.assertEqual(unsupported("Here is $20 and 10% off", ["we can give 10% off"]), ["$20"])


if __name__ == "__main__":
    unittest.main()

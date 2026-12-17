"""Safety rules, tested without calling the model."""
import json
import unittest
from datetime import date
from types import SimpleNamespace as NS
from unittest.mock import patch

from app.llm import LLM
from app.agent import Agent, Session, claims_action, read_answer
from app.store import RequestError, Store


class FakeLLM:
    """Plays back scripted turns: a string is a reply, a tuple is a tool call."""
    def __init__(self, *turns):
        self.turns = list(turns)
        self.chat = NS(completions=NS(create=self.create))

    def create(self, **_):
        turn = self.turns.pop(0)
        if isinstance(turn, Exception):
            raise turn
        if isinstance(turn, str):
            msg = NS(content=turn, tool_calls=None)
        else:
            msg = NS(content="", tool_calls=[NS(id="1", function=NS(name=turn[0], arguments=json.dumps(turn[1])))])
        return NS(choices=[NS(message=msg)])


def change(kind, order, address=""):
    return (kind, {"order_id": order, "new_address": address} if address else {"order_id": order})


def cancel(order=None, reason="not_given"):
    return ("cancel_order", {"order_id": order, "reason": reason}) if order else ("cancel_subscription", {"reason": reason})


class Base(unittest.TestCase):
    def setUp(self):
        self.store = Store(today=lambda: date(2026, 12, 16))
        self.s = Session("s1")

    def agent(self, *turns, verified=True):
        if verified:
            self.s.customer = self.store.find_customer("emma@example.com", "1021")
        return Agent(self.store, LLM(FakeLLM(*turns)))

    def status(self, oid):
        return self.store.rows("SELECT status FROM orders WHERE id=?", (oid,))[0]["status"]


class Rules(Base):
    def test_no_data_before_verification(self):
        a = self.agent(verified=False)
        for name, args in [change("cancel_order", "W1002"), change("skip_week", "W1002")]:
            with self.assertRaises(RequestError):
                a.use_tool(self.s, name, args)

    def test_prompt_holds_only_the_verified_customers_orders(self):
        a = self.agent(verified=False)
        self.assertNotIn("W1001", a._access(self.s))
        self.s.customer = self.store.find_customer("emma@example.com", "1021")
        self.assertIn("W1001", a._access(self.s))
        self.assertNotIn("W2001", a._access(self.s))

    def test_verification_locks_after_three_failures(self):
        a = self.agent(verified=False)
        self.s.typed = "emma@example.com 0 1021"
        for _ in range(3):
            self.assertFalse(a.use_tool(self.s, "verify_customer", {"email": "emma@example.com", "postcode": "0"})["verified"])
        with self.assertRaises(RequestError):
            a.use_tool(self.s, "verify_customer", {"email": "emma@example.com", "postcode": "1021"})

    def test_cannot_touch_another_customers_order(self):
        with self.assertRaises(RequestError):
            self.agent().use_tool(self.s, *change("skip_week", "W2001"))

    def test_skip_runs_only_after_yes(self):
        a = self.agent(change("skip_week", "W1002"))
        self.assertIn("yes or no", a.reply(self.s, "skip next week"))
        self.assertEqual(self.status("W1002"), "scheduled")
        a.reply(self.s, "yes please")
        self.assertEqual(self.status("W1002"), "skipped")

    def test_no_changes_nothing(self):
        a = self.agent(change("skip_week", "W1002"))
        a.reply(self.s, "skip next week")
        a.reply(self.s, "no thanks")
        self.assertEqual(self.status("W1002"), "scheduled")
        self.assertIsNone(self.store.open_request("s1"))

    def test_cancel_needs_staff_approval_and_runs_once(self):
        a = self.agent(cancel("W1003"), cancel("W1003", "insists"))
        a.reply(self.s, "cancel it")
        a.reply(self.s, "cancel anyway")
        a.reply(self.s, "yes")
        self.assertEqual(self.status("W1003"), "scheduled")
        self.store.review_request(1, True)
        self.assertEqual(self.status("W1003"), "cancelled")
        with self.assertRaises(RequestError):
            self.store.review_request(1, True)

    def test_rejected_cancel_keeps_order(self):
        a = self.agent(cancel("W1003"), cancel("W1003", "insists"))
        a.reply(self.s, "cancel it")
        a.reply(self.s, "cancel anyway")
        a.reply(self.s, "yes")
        self.store.review_request(1, False)
        self.assertEqual(self.status("W1003"), "scheduled")

    def test_staff_cannot_approve_unconfirmed_request(self):
        a = self.agent(cancel("W1003"), cancel("W1003", "insists"))
        a.reply(self.s, "cancel it")
        a.reply(self.s, "cancel anyway")
        with self.assertRaises(RequestError):
            self.store.review_request(1, True)

    def test_address_change(self):
        a = self.agent(change("change_address", "W1002", "99 New Street, Auckland 1010"))
        a.reply(self.s, "change address")
        a.reply(self.s, "confirm")
        self.assertEqual(self.store.orders_for("C1")[1]["address"], "99 New Street, Auckland 1010")

    def test_dispatched_order_is_locked(self):
        with self.assertRaises(RequestError):
            self.agent().use_tool(self.s, *change("cancel_order", "W1001"))

    def test_locked_order_goes_to_a_person(self):
        out = self.agent(change("cancel_order", "W1001")).reply(self.s, "cancel today's order")
        self.assertIn("ticket T1", out)
        self.assertEqual(self.status("W1001"), "out_for_delivery")

    def test_no_delivery_next_week(self):
        a = self.agent(change("skip_week", "W3002"), change("skip_week", "W3002"), verified=False)
        self.s.customer = self.store.find_customer("aroha@example.com", "8013")
        self.assertIn("don't have a delivery next week", a.reply(self.s, "skip next week"))
        self.assertIsNone(self.store.open_request("s1"))
        self.assertIn("yes or no", a.reply(self.s, "skip the 3 January one then"))

    def test_second_skip_says_already_skipped(self):
        a = self.agent(change("skip_week", "W1002"), change("skip_week", "W1002"))
        a.reply(self.s, "skip next week")
        a.reply(self.s, "yes")
        self.assertIn("already skipped", a.reply(self.s, "skip next week"))
        self.assertEqual(self.store.rows("SELECT * FROM tickets"), [])

    def test_monday_midnight_cutoff(self):
        # W1002 is delivered on Sunday 27 December, so changes close on Monday 21 December
        self.store.today = lambda: date(2026, 12, 21)
        self.assertTrue(self.store.orders_for("C1")[1]["can_change"])
        self.store.today = lambda: date(2026, 12, 22)
        self.assertFalse(self.store.orders_for("C1")[1]["can_change"])

    def test_only_plain_answers_confirm(self):
        for t in ("yes", "Yes, please!", "ok go ahead", "that's right, yes"):
            self.assertEqual(read_answer(t), "yes", t)
        for t in ("yes but a different week", "is that ok?", "what does yes do", "yes no", "cancel"):
            self.assertIsNone(read_answer(t), t)

    def test_waits_for_the_soonest_model(self):
        def limited(seconds):
            e = RuntimeError("429")
            e.status_code, e.response = 429, NS(headers={"retry-after": str(seconds)})
            return e
        a = self.agent(limited(864), limited(3), limited(864), "Hello")
        with patch("app.llm.time.sleep") as sleep:
            self.assertEqual(a.reply(self.s, "hi"), "Hello")
        sleep.assert_called_once_with(3.5)

    def test_azure_first_then_groq_backup(self):
        a = self.agent("from groq")
        a.llm.azure = FakeLLM(RuntimeError("azure down"))
        a.llm.models.insert(0, "azure/my-deployment")
        self.assertEqual(a.reply(self.s, "hi"), "from groq")
        a.llm.azure = FakeLLM("from azure")
        self.assertEqual(a.reply(self.s, "hi"), "from azure")

    def test_false_claim_is_blocked_and_retried(self):
        a = self.agent("I've submitted a request to skip W1002.", change("skip_week", "W1002"))
        self.assertIn("yes or no", a.reply(self.s, "skip next week"))
        a = self.agent("I\u2019ve cancelled it.", "Your order has been cancelled.")
        self.assertIn("Nothing has been changed", a.reply(Session("s2"), "cancel"))

    def test_copied_confirmation_is_blocked(self):
        self.assertTrue(claims_action("Just to check: you'd like to cancel your order. Please reply yes or no."))

    def test_honest_replies_are_not_blocked(self):
        for t in ("Your box is out for delivery today.", "Hand it to the driver at your next delivery.",
                  "You can skip a week before Monday midnight.", "I'll need the full work address with postcode.",
                  "Order W1002 is skipped, so your next box is W1003.",
                  "Hand the box to the driver and we'll send it to our recycling partners."):
            self.assertFalse(claims_action(t), t)

    def test_model_failure_changes_nothing(self):
        out = self.agent(RuntimeError("down"), RuntimeError("down")).reply(self.s, "skip")
        self.assertIn("nothing has been changed", out)

    def test_model_cannot_invent_credentials(self):
        a = self.agent(verified=False)
        with self.assertRaises(RequestError):
            a.use_tool(self.s, "verify_customer", {"email": "emma@example.com", "postcode": "1021"})
        self.assertEqual(self.s.attempts, 0)

    def test_handoff_always_opens_a_ticket(self):
        out = self.agent(("handoff_to_human", {"reason": "Allergen question"})).reply(self.s, "any peanuts?")
        self.assertIn("ticket T1", out)
        self.assertEqual(len(self.store.rows("SELECT * FROM tickets")), 1)

    def test_address_needs_a_postcode(self):
        with self.assertRaises(RequestError):
            self.agent().use_tool(self.s, *change("change_address", "W1002", "99 New Street"))


if __name__ == "__main__":
    unittest.main()

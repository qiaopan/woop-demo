"""Cancellation flow: ask why once, suggest one alternative, never block the customer."""
import unittest

from app.agent import review_text
from app.store import RequestError
from tests.test_rules import Base, cancel


class Cancelling(Base):
    def waiting(self):
        return [r["type"] for r in self.store.rows("SELECT type FROM requests WHERE status='pending_approval'")]

    def order(self, oid):
        return next(o for o in self.store.orders_for("C1") if o["order_id"] == oid)

    def test_travelling_is_offered_a_skip(self):
        a = self.agent(cancel(), cancel(reason="travelling"))
        self.assertIn("telling me why", a.reply(self.s, "cancel my subscription"))
        self.assertIn("skip your", a.reply(self.s, "going on holiday"))
        a.reply(self.s, "yes")
        self.assertEqual(self.status("W1002"), "skipped")
        self.assertEqual(self.store.subscription("C1"), "active")

    def test_discount_is_never_given_by_the_assistant(self):
        a = self.agent(cancel("W1003", "too_expensive"))
        self.assertIn("can't give discounts myself", a.reply(self.s, "cancel, too expensive"))
        a.reply(self.s, "yes")
        self.assertEqual(self.order("W1003")["discount_percent"], 0)
        self.assertEqual(self.waiting(), ["apply_discount"])
        self.assertIn("15% off", review_text(self.store.review_request(1, True)))
        self.assertEqual(self.order("W1003")["price"], "$118.15")

    def test_only_one_discount_per_customer(self):
        self.store.db.execute("UPDATE orders SET discount=15 WHERE id='W1002'")
        a = self.agent(cancel("W1003", "too_expensive"))
        self.assertIn("cancel your order", a.reply(self.s, "cancel, too expensive"))

    def test_change_menu(self):
        a = self.agent(cancel("W1003", "menu"), ("change_menu", {"order_id": "W1003", "menu": "Veggie Box"}))
        self.assertIn("Veggie Box", a.reply(self.s, "cancel, don't like the food"))
        a.reply(self.s, "veggie")
        a.reply(self.s, "yes")
        self.assertEqual(self.order("W1003")["box"], "Veggie Box, 2 people, 4 nights")

    def test_saying_no_to_the_offer_goes_straight_to_cancelling(self):
        a = self.agent(cancel(reason="travelling"))
        a.reply(self.s, "cancel my subscription, I'm travelling")
        self.assertIn("cancel your whole subscription", a.reply(self.s, "no"))
        a.reply(self.s, "yes")
        self.assertEqual(self.store.subscription("C1"), "active")  # still needs staff
        self.store.review_request(2, True)
        self.assertEqual(self.store.subscription("C1"), "cancelled")
        self.assertEqual([self.status(o) for o in ("W1001", "W1002", "W1003")], ["out_for_delivery", "cancelled", "cancelled"])

    def test_only_one_offer_then_cancel(self):
        a = self.agent(cancel("W1003", "travelling"), cancel("W1003", "too_expensive"))
        a.reply(self.s, "cancel, I'm away")
        self.assertIn("cancel your order", a.reply(self.s, "actually it's the price, cancel it"))

    def test_waiting_discount_does_not_block_cancelling(self):
        a = self.agent(cancel("W1003", "too_expensive"), cancel("W1003", "insists"))
        for text in ("cancel, too expensive", "yes", "just cancel it", "yes"):
            a.reply(self.s, text)
        self.assertEqual(self.waiting(), ["cancel_order"])
        with self.assertRaises(RequestError):
            self.store.review_request(1, True)  # the old discount can no longer be approved


if __name__ == "__main__":
    unittest.main()

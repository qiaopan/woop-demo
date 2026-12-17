"""Visitors must not see each other's data, and the daily AI cap must hold."""
import os
import unittest
from unittest import mock

with mock.patch.dict(os.environ, {"GROQ_API_KEY": "test", "AZURE_OPENAI_API_KEY": ""}):
    from app import server


class ServerTest(unittest.TestCase):
    def test_visitors_are_separate(self):
        a, b = server.space("a"), server.space("b")
        a.store.db.execute("UPDATE orders SET status='cancelled'")
        a.inbox.tickets.clear()
        self.assertEqual(b.store.rows("SELECT * FROM orders WHERE status='cancelled'"), [])
        self.assertTrue(b.inbox.tickets)

    def test_reset_only_affects_one_visitor(self):
        a, b = server.space("a"), server.space("b")
        self.assertIsNot(server.space("a", new=True), a)
        self.assertIs(server.space("b"), b)

    def test_old_visitors_are_dropped(self):
        for i in range(server.MAX_SPACES + 5):
            server.space(f"v{i}")
        self.assertEqual(len(server.spaces), server.MAX_SPACES)

    def test_daily_cap(self):
        budget = server.Budget(total=3, each=2)
        self.assertEqual([budget.take(w) for w in ("x", "x", "x", "y", "y")], [True, True, False, True, False])
        self.assertTrue(all(server.Budget(0, 0).take("x") for _ in range(50)))


if __name__ == "__main__":
    unittest.main()

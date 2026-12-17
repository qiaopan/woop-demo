"""Mock order system: SQLite data, change requests and the audit log.

The assistant can read from here and *submit* requests. Only `confirm_request`
(customer said yes) and `review_request` (staff decision) can change an order,
and neither is exposed to the model as a tool.
"""
import sqlite3
import threading
from datetime import date, datetime, timedelta

NEEDS_APPROVAL = {"cancel_order", "cancel_subscription", "apply_discount"}
DISCOUNT = 15  # percent, mock policy: one per customer, staff decide
MENUS = {"Classic Box": 139.0, "Veggie Box": 109.0, "Family Box": 219.0, "Quick Box": 149.0}  # mock menus and prices

SCHEMA = """
CREATE TABLE customers (id TEXT PRIMARY KEY, name TEXT, email TEXT, postcode TEXT,
  subscription TEXT DEFAULT 'active');
CREATE TABLE orders (id TEXT PRIMARY KEY, customer_id TEXT, box TEXT, delivery_date TEXT,
  window TEXT, address TEXT, status TEXT, tracking TEXT,
  price REAL, discount INTEGER DEFAULT 0);
CREATE TABLE requests (id INTEGER PRIMARY KEY, customer_id TEXT, order_id TEXT, type TEXT,
  detail TEXT, status TEXT, created_at TEXT, session_id TEXT);
CREATE TABLE tickets (id INTEGER PRIMARY KEY, customer_id TEXT, reason TEXT, created_at TEXT);
CREATE TABLE audit (id INTEGER PRIMARY KEY, at TEXT, actor TEXT, action TEXT, detail TEXT);
"""


class RequestError(Exception):
    """A change that the business rules do not allow. The text is safe to show."""


class AlreadyDone(RequestError):
    """The order was skipped or cancelled earlier."""


class OrderLocked(RequestError):
    """The order is real but past its cut-off, so a person has to look at it."""


def nice_date(iso):
    d = date.fromisoformat(iso)
    return f"{d:%A} {d.day} {d:%B}"


class Store:
    def __init__(self, path=":memory:", today=None):
        self.today = today or date.today
        self.lock = threading.RLock()
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.reset()

    # ---------- data ----------
    def reset(self):
        with self.lock:
            for t in ("customers", "orders", "requests", "tickets", "audit"):
                self.db.execute(f"DROP TABLE IF EXISTS {t}")
            self.db.executescript(SCHEMA)
            today = self.today()
            sunday = today + timedelta(days=(6 - today.weekday()) or 7)
            self.db.executemany("INSERT INTO customers (id,name,email,postcode) VALUES (?,?,?,?)", [
                ("C1", "Emma Wilson", "emma@example.com", "1021"),
                ("C2", "Liam Chen", "liam@example.com", "6011"),
                ("C3", "Aroha Smith", "aroha@example.com", "8013"),
            ])
            emma, liam, aroha = ("12 Sample Street, Auckland 1021",
                                 "8 Example Terrace, Wellington 6011",
                                 "45 Placeholder Road, Christchurch 8013")
            weeks = [(sunday + timedelta(weeks=w)).isoformat() for w in range(3)]
            rows = [
                ("W1001", "C1", "Classic Box, 2 people, 4 nights", today.isoformat(), "2pm-6pm",
                 emma, "out_for_delivery", "Driver is 6 stops away, estimated arrival 4:30pm"),
                ("W1002", "C1", "Classic Box, 2 people, 4 nights", weeks[1], "2pm-6pm", emma, "scheduled", ""),
                ("W1003", "C1", "Classic Box, 2 people, 4 nights", weeks[2], "2pm-6pm", emma, "scheduled", ""),
                ("W2001", "C2", "Family Box, 4 people, 5 nights", weeks[1], "8am-12pm", liam, "scheduled", ""),
                ("W2002", "C2", "Family Box, 4 people, 5 nights", weeks[2], "8am-12pm", liam, "scheduled", ""),
                ("W3001", "C3", "Veggie Box, 2 people, 3 nights", (today + timedelta(days=2)).isoformat(),
                 "8am-12pm", aroha, "packed", "Packed and waiting for the courier"),
                ("W3002", "C3", "Veggie Box, 2 people, 3 nights", weeks[2], "8am-12pm", aroha, "scheduled", ""),
            ]
            self.db.executemany(
                "INSERT INTO orders (id,customer_id,box,delivery_date,window,address,status,tracking,price) "
                "VALUES (?,?,?,?,?,?,?,?,?)", [r + (MENUS[r[2].split(",")[0]],) for r in rows])
            self.db.commit()
            self.log("system", "demo_reset", "Mock data loaded")

    def rows(self, sql, args=()):
        with self.lock:
            return [dict(r) for r in self.db.execute(sql, args)]

    def log(self, actor, action, detail=""):
        with self.lock:
            self.db.execute("INSERT INTO audit (at,actor,action,detail) VALUES (?,?,?,?)",
                            (datetime.now().strftime("%H:%M:%S"), actor, action, detail))
            self.db.commit()

    # ---------- read ----------
    def find_customer(self, email, postcode):
        found = self.rows("SELECT * FROM customers WHERE email=? AND postcode=?",
                          (str(email).strip().lower(), str(postcode).strip()))
        return found[0] if found else None

    def order_view(self, o):
        delivery = date.fromisoformat(o["delivery_date"])
        cutoff = delivery - timedelta(days=delivery.weekday())  # Monday midnight of that week
        today = self.today()
        weeks = ((delivery - timedelta(days=delivery.weekday())) - (today - timedelta(days=today.weekday()))).days // 7
        return {
            "when": {0: "this week", 1: "next week"}.get(weeks, f"in {weeks} weeks"),
            "order_id": o["id"], "box": o["box"], "status": o["status"],
            "delivery": nice_date(o["delivery_date"]), "delivery_date": o["delivery_date"],
            "price": f"${o['price'] * (100 - o['discount']) / 100:.2f}", "discount_percent": o["discount"],
            "window": o["window"], "address": o["address"], "tracking": o["tracking"],
            "changes_close": nice_date(cutoff.isoformat()) + " at midnight",
            "can_change": o["status"] == "scheduled" and self.today() <= cutoff,
        }

    def orders_for(self, customer_id):
        return [self.order_view(o) for o in self.rows(
            "SELECT * FROM orders WHERE customer_id=? ORDER BY delivery_date", (customer_id,))]

    # ---------- change requests ----------
    def _changeable(self, customer_id, order_id):
        order = next((o for o in self.orders_for(customer_id) if o["order_id"] == order_id), None)
        if not order:  # same message whether it is missing or someone else's
            raise RequestError(f"I can't find order {order_id} on your account.")
        if order["status"] in ("skipped", "cancelled"):
            raise AlreadyDone(f"Order {order_id} ({order['delivery']}) is already {order['status']}, "
                              "so there is nothing more to change.")
        if not order["can_change"]:
            raise OrderLocked(
                f"Order {order_id} ({order['delivery']}) can't be changed online: it is "
                f"{order['status'].replace('_', ' ')} and changes closed on {order['changes_close']}.")
        return order

    def subscription(self, customer_id):
        return self.rows("SELECT subscription FROM customers WHERE id=?", (customer_id,))[0]["subscription"]

    def check(self, customer_id, order_id, kind):
        """Raise if this change is not allowed. Used before asking, before recording and before confirming."""
        if kind == "cancel_subscription":
            if self.subscription(customer_id) != "active":
                raise AlreadyDone("Your subscription is already cancelled.")
            return {"order_id": f"SUB-{customer_id}", "delivery": "", "box": ""}
        order = self._changeable(customer_id, order_id)
        if kind == "apply_discount" and any(o["discount_percent"] for o in self.orders_for(customer_id)):
            raise RequestError("This customer has already had a discount.")
        return order

    def submit_request(self, session_id, customer_id, order_id, kind, detail=""):
        """Record what the customer wants. Nothing is changed here."""
        with self.lock:
            order = self.check(customer_id, order_id, kind)
            order_id = order["order_id"]
            # a waiting discount must never stop someone from cancelling
            if self.rows("SELECT 1 FROM requests WHERE order_id=? AND status='pending_approval' "
                         "AND (type!='apply_discount' OR type=?)", (order_id, kind)):
                raise RequestError(f"{order_id} already has a request waiting for our team.")
            self.db.execute("UPDATE requests SET status='superseded' WHERE session_id=? "
                            "AND status='awaiting_confirmation'", (session_id,))
            cur = self.db.execute(
                "INSERT INTO requests (customer_id,order_id,type,detail,status,created_at,session_id) "
                "VALUES (?,?,?,?,'awaiting_confirmation',?,?)",
                (customer_id, order_id, kind, detail, datetime.now().strftime("%H:%M:%S"), session_id))
            self.log("assistant", "request_submitted", f"#{cur.lastrowid} {kind} {order_id}, not executed")
            return self.request(cur.lastrowid), order

    def request(self, rid):
        found = self.rows("SELECT * FROM requests WHERE id=?", (rid,))
        return found[0] if found else None

    def open_request(self, session_id):
        found = self.rows("SELECT * FROM requests WHERE session_id=? AND "
                          "status='awaiting_confirmation'", (session_id,))
        return found[0] if found else None

    def _move(self, rid, old, new):
        """Atomic status change, so a double click cannot run a request twice."""
        cur = self.db.execute("UPDATE requests SET status=? WHERE id=? AND status=?", (new, rid, old))
        self.db.commit()
        if not cur.rowcount:
            raise RequestError("That request has already been handled.")

    def confirm_request(self, rid):
        with self.lock:
            req = self.request(rid)
            self.check(req["customer_id"], req["order_id"], req["type"])  # re-check: time may have passed
            new = "pending_approval" if req["type"] in NEEDS_APPROVAL else "completed"
            self._move(rid, "awaiting_confirmation", new)
            self.log("customer", "confirmed", f"#{rid} {req['type']} {req['order_id']}")
            if new == "pending_approval":
                self.log("system", "sent_for_approval", f"#{rid} {req['type']}, waiting for staff")
                if req["type"].startswith("cancel"):  # they chose to cancel, so drop any discount request
                    self.db.execute("UPDATE requests SET status='superseded' WHERE customer_id=? "
                                    "AND type='apply_discount' AND status='pending_approval'", (req["customer_id"],))
                    self.db.commit()
            else:
                self._execute(req)
            return self.request(rid)

    def decline_request(self, rid):
        with self.lock:
            self._move(rid, "awaiting_confirmation", "withdrawn")
            self.log("customer", "declined", f"#{rid}, nothing changed")

    def review_request(self, rid, approve):
        with self.lock:
            req = self.request(rid)
            if not req:
                raise RequestError("Unknown request.")
            self._move(rid, "pending_approval", "completed" if approve else "rejected")
            self.log("staff", "approved" if approve else "rejected", f"#{rid} {req['type']} {req['order_id']}")
            if approve:
                self._execute(req)
            return self.request(rid)

    def _execute(self, req):
        kind, oid, detail = req["type"], req["order_id"], req["detail"]
        run = self.db.execute
        if kind == "skip_week":
            run("UPDATE orders SET status='skipped' WHERE id=?", (oid,))
        elif kind == "cancel_order":
            run("UPDATE orders SET status='cancelled' WHERE id=?", (oid,))
        elif kind == "change_address":
            run("UPDATE orders SET address=? WHERE id=?", (detail, oid))
        elif kind == "change_menu":  # "Classic Box, 2 people" -> "Veggie Box, 2 people"
            run("UPDATE orders SET box=? || substr(box, instr(box, ',')), price=? WHERE id=?", (detail, MENUS[detail], oid))
        elif kind == "apply_discount":
            run("UPDATE orders SET discount=? WHERE id=?", (DISCOUNT, oid))
        elif kind == "cancel_subscription":
            run("UPDATE customers SET subscription='cancelled' WHERE id=?", (req["customer_id"],))
            run("UPDATE orders SET status='cancelled' WHERE customer_id=? AND status='scheduled'", (req["customer_id"],))
        self.log("system", "executed", f"#{req['id']} {kind} {oid}")

    def add_ticket(self, customer_id, reason):
        with self.lock:
            cur = self.db.execute("INSERT INTO tickets (customer_id,reason,created_at) VALUES (?,?,?)",
                                  (customer_id, reason, datetime.now().strftime("%H:%M:%S")))
            self.log("assistant", "handed_to_human", f"Ticket T{cur.lastrowid}: {reason}")
            return f"T{cur.lastrowid}"

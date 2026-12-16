# Woop Demo

A small customer service agent for a meal kit company. I built it as an interview prototype.

**This is a demo.** All customers, orders and tracking details are made up. It is not affiliated with Woop, does not connect to any Woop system, and has not been used in production. A few help articles paraphrase public pages on woop.co.nz; the source of each is listed in `data/faq.json`.

## What it does

| Request | What happens |
|---|---|
| Where is my order? | Verifies email and postcode first, then answers |
| Skip a week, change an address | Customer confirms, then the order system makes the change |
| Cancel an order | Customer confirms, then a staff member approves or rejects it |
| General questions | Answered only from the help articles |
| Anything it can't answer, such as allergens | Says so and opens a ticket for a person |

## Run it

You need Python 3.10 or later and either a free [Groq API key](https://console.groq.com/keys) or an Azure OpenAI deployment. If both are set, Azure is used first and Groq is the backup.

```bash
cp .env.example .env
```

Add your key to `.env`, then:

```bash
./run.sh
```

Open http://localhost:8010. Run the tests, which use no API calls, with:

```bash
.venv/bin/python -m unittest
```

Mock logins: `emma@example.com` / `1021`, `liam@example.com` / `6011`, `aroha@example.com` / `8013`.

## How it works

```
Customer message
  -> plain yes/no to an open request?  handled by code, no model involved
  -> otherwise the model + tools       verify, skip, change address, cancel, hand off
       -> checks in code               identity, ownership, Monday cut-off
       -> request recorded             "awaiting confirmation", nothing changed
  -> customer says yes
       low risk  -> order system makes the change
       cancel    -> staff approval -> order system makes the change
Every step is written to the audit log.
```

The model understands language. Code decides what is allowed:

- The model has no tool that changes an order. It can only submit a request.
- The customer ID comes from the verified session, never from the model.
- Another customer's data is never placed in the prompt. Verification locks after three failures.
- Confirmations are read by code and only plain answers count. "Yes, but a different week" confirms nothing.
- If the model claims an action it did not take, the reply is blocked and retried. I added this after seeing it happen in testing.
- If the model provider is down, the assistant says so and nothing changes.

| File | Purpose |
|---|---|
| `app/agent.py` | Model loop, tools and reply checks |
| `app/store.py` | Mock order system, requests, approvals and audit log (in-memory SQLite) |
| `app/server.py` | Local web server |
| `static/index.html` | Customer chat and staff view |
| `tests/test_rules.py` | Safety rule tests |

## Limits

- Groq's free tier allowed 100 requests per model per day on my account. The app waits out short limits and moves to a backup model when a daily quota runs out.
- The staff view has no sign-in, and email plus postcode is light verification. Both would need to be stronger in a real system.
- Five help articles fit in the prompt. A larger set would need retrieval.
- The false claim check matches phrases, so it can miss unusual wording. The order data is still safe because the model cannot change it.
- Data resets when the page is refreshed or the server restarts.

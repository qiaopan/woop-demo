# Woop Demo

A small customer service assistant for a meal kit company, with a person in charge of anything risky. I built it as an interview prototype.

**This is a demo.** All customers, orders, prices and tickets are made up. It is not affiliated with Woop, does not connect to any Woop system, and has not been used in production. Sending a reply is simulated. A few help articles paraphrase public pages on woop.co.nz; the source of each is in `data/faq.json`.

## What it does

**Customer chat**

| Request | What happens |
|---|---|
| Where is my order? | Checks email and postcode first, then answers |
| Skip a week, change address or menu | Customer confirms, then the order system makes the change |
| Cancel an order or subscription | Asks why once, suggests one alternative, then customer confirms and staff approve |
| Discount | The assistant can only ask staff. It cannot give one |
| Anything it can't answer, such as allergens | Says so and opens a ticket for a person |

**Support inbox**

1. A new ticket comes in.
2. The app finds the most similar answered tickets.
3. The model drafts a reply from them and shows which ones it used.
4. A person edits, approves and sends it.
5. The approved reply becomes an example for the next similar ticket.

**Weekly feedback report**

Labels 60 mock call notes and recipe reviews, then shows the top five problems, the recipes involved and real quotes from the text. The model only labels each item; counting and ranking are plain code. Open it from **Weekly report** in the header.

## Run it

You need Python 3.10 or later and either a free [Groq API key](https://console.groq.com/keys) or an Azure OpenAI deployment. If both are set, Azure is used first and Groq is the backup.

```bash
cp .env.example .env
```

Add your key to `.env`, then:

```bash
./run.sh
```

Open http://localhost:8010. Mock logins: `emma@example.com` / `1021`, `liam@example.com` / `6011`, `aroha@example.com` / `8013`.

Run the tests, which make no API calls:

```bash
.venv/bin/python -m unittest
```

Create the weekly report, which also prints its accuracy on 20 labelled items:

```bash
./run.sh app.feedback
```

Run the retrieval check:

```bash
./run.sh app.eval_retrieval
```

## Design: the model understands, code decides

```
Cancel request
  -> model reports the reason            too expensive / menu / travelling / other
  -> code picks one alternative          ask staff for a discount / change menu / skip / none
       accepted  -> normal confirmation  (a discount waits for staff)
       declined  -> cancel: customer confirms -> staff approve
```

- The model has no tool that changes an order or gives a discount. It can only submit a request.
- The customer ID comes from the verified session, never from the model.
- Yes and no are read by code. "Yes, but a different week" confirms nothing.
- One alternative per chat. Saying "cancel anyway" always works, because making it hard to leave is bad for customers.
- A waiting discount never blocks a cancellation, and each customer can have only one.

## Models

| Job | Model |
|---|---|
| Chat and drafts | gpt-4o on Azure, with Groq models (gpt-oss-120b, qwen3.8-27b, gpt-oss-20b) as backup |
| Ticket search | text-embedding-3-small on Azure |

## How ticket search works

Each past ticket (subject and message) is turned into a vector. A new ticket is compared with all of them by cosine similarity. The top three that score at least 0.42 go to the model. If none do, there is no draft and a person writes the reply.

I compared it with plain word matching on 26 questions I wrote and labelled: 20 with a matching past ticket and 6 without.

| | Embeddings | Word matching |
|---|---|---|
| Right ticket in top 3 | 20/20 | 11/20 |
| Right ticket first | 17/20 | 4/20 |
| Correctly found nothing | 6/6 | 2/6 |

This is a small set written by me, and I chose the 0.42 cut-off on the same questions, so real results would be lower. Word matching is only a fallback if the embedding call fails.

With 24 tickets a loop is enough. With many thousands I would use a vector index, for example in MongoDB Atlas.

## How it avoids wrong answers

- Drafts must name the past tickets they used. No source, no draft.
- A draft is blocked if it contains an amount, percentage, link, refund, discount or free offer that is not in the past replies.
- "I've told the courier" is marked `[check: has this been done?]`, and a reply with an open `[check]` cannot be sent.
- Health and allergy messages never get an AI draft.
- In chat, if the model claims an action it did not take, the reply is blocked and retried.

## How it handles prompt injection

I assume the model can be fooled, so being fooled must not matter much:

- Customer text is passed as data, and the model is told to treat it that way. This helps but is not a guarantee.
- The drafting model has no tools. The chat model's tools can only submit requests.
- Checks run in code after the model. The customer's own words don't count as a source, so asking for 50% off doesn't make 50% allowed.
- Messages that look like instructions are flagged for staff and never added to the examples.
- A person approves every reply, discount and cancellation.

## Host it

Every page load gets its own copy of the mock data, so several people can use one link. To build the image, first create the report with `./run.sh app.feedback`, then run `docker build -t woop-demo .`. The container listens on port 8080. Pass the keys from `.env.example` as environment variables, and set these to limit cost:

- `DAILY_AI_REQUESTS`: cap for everyone together
- `DAILY_AI_REQUESTS_PER_VISITOR`: cap for each network address

## What is missing before real use

- Sign-in for staff and stronger customer verification.
- Real order and ticket systems, and saved data. This demo keeps everything in memory.
- Personal details removed from past tickets before they are stored or sent to a model.
- A larger test set from real tickets, and tracking of how often staff edit drafts.
- A way to expire old examples when a policy changes.
- Feedback labels written by the support team. The demo scored 20/20, but the text and labels were written together, so that only shows the check works.
- A measure of whether the alternatives help: compare with a group that isn't offered one, and look at who is still ordering weeks later.
- Monitoring and per-user rate limits. The demo only has a simple daily cap on AI requests.

## Files

| File | Purpose |
|---|---|
| `app/agent.py` | Chat: tools, cancellation flow and reply checks |
| `app/inbox.py` | Support inbox: drafts, checks, sending and learning |
| `app/feedback.py` | Weekly feedback report |
| `app/retrieval.py` | Similar ticket search |
| `app/store.py` | Mock order system, requests, approvals and audit log |
| `app/llm.py` | Model calls and backup models |
| `app/server.py`, `static/index.html` | Local web page |
| `app/eval_retrieval.py` | Retrieval check |
| `tests/` | Safety rule tests |

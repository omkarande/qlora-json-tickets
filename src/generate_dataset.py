"""Synthetic support emails -> strict JSON. Frozen splits. No extra deps."""

from __future__ import annotations

import json
import random
from pathlib import Path

CATEGORIES = ("billing", "bug", "account", "feature", "other")
PRIORITIES = ("P0", "P1", "P2", "P3")
SENTIMENTS = ("angry", "frustrated", "neutral", "positive")

SYSTEM = (
    "Extract a support ticket as JSON only. No markdown. Schema:\n"
    '{"category":"billing"|"bug"|"account"|"feature"|"other",'
    '"priority":"P0"|"P1"|"P2"|"P3",'
    '"sentiment":"angry"|"frustrated"|"neutral"|"positive",'
    '"needs_human":true|false,'
    '"summary":"<one sentence>"}\n'
    "P0: outage, double charge, lockout, data loss. "
    "P1: core feature broken, work blocked. "
    "P2: workaround exists. "
    "P3: question, cosmetic, feature request. "
    "needs_human true if legal, refund over $100, abuse, or the user asks for a person."
)


def ticket(
    category: str,
    priority: str,
    sentiment: str,
    needs_human: bool,
    summary: str,
    email: str,
) -> dict:
    label = {
        "category": category,
        "priority": priority,
        "sentiment": sentiment,
        "needs_human": needs_human,
        "summary": summary,
    }
    return {
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": email.strip()},
            {"role": "assistant", "content": json.dumps(label, ensure_ascii=False)},
        ],
        "label": label,
    }


def build(rng: random.Random) -> list[dict]:
    rows: list[dict] = []

    templates: list[tuple] = [
        (
            "billing",
            "P0",
            "angry",
            True,
            "Customer charged twice and wants a refund and a human.",
            "YOU CHARGED ME TWICE. $240 yesterday and $240 again today. I want a refund NOW and I want to talk to a real person, not a bot.",
        ),
        (
            "billing",
            "P0",
            "frustrated",
            True,
            "Invoice shows a $180 charge the customer does not recognize.",
            "hey so my card just got hit for 180 usd and i never clicked buy?? please reverse this, also can a human look at it i'm not filling 12 forms",
        ),
        (
            "billing",
            "P1",
            "frustrated",
            False,
            "Subscription renewed after the customer thought they cancelled.",
            "I cancelled last month (I have the email) but you still billed the annual plan. Need this reversed. Not asking for a manager yet, just fix the billing.",
        ),
        (
            "billing",
            "P2",
            "neutral",
            False,
            "Customer wants a copy of last quarter's invoices.",
            "Hi, could you send invoices for April–June to finance@acme.io? No rush, PDF is fine.",
        ),
        (
            "billing",
            "P3",
            "neutral",
            False,
            "Question about student discount eligibility.",
            "do u guys still do student pricing? i'm on the pro monthly. not blocked, just wondering",
        ),
        (
            "bug",
            "P0",
            "angry",
            False,
            "Production dashboard is down for the whole team.",
            "Dashboard is WHITE SCREEN for everyone on our org since 09:14 UTC. We cannot see live orders. This is an outage. Restarting browsers did nothing.",
        ),
        (
            "bug",
            "P0",
            "frustrated",
            False,
            "Export job deleted the customer's dataset.",
            "I hit export CSV and the project folder is GONE. 14k rows. This is data loss. Please recover from backup. I'm trying not to panic.",
        ),
        (
            "bug",
            "P1",
            "frustrated",
            False,
            "Checkout fails with 500 so the store cannot take payments.",
            "Checkout returns HTTP 500 on /pay. Customers cannot complete orders. Stripe is fine on our side. Started after yesterday's deploy.",
        ),
        (
            "bug",
            "P2",
            "neutral",
            False,
            "CSV export is slow but completes if left running.",
            "Export takes ~12 minutes for 50k rows. It does finish. Annoying but we have a workaround (split by week). Flagging it.",
        ),
        (
            "bug",
            "P3",
            "positive",
            False,
            "Minor UI typo on the settings page.",
            "tiny thing: settings page says 'Recieve emails' — missing i. Love the new layout though!",
        ),
        (
            "account",
            "P0",
            "angry",
            True,
            "User locked out of admin after 2FA reset and asks for a person.",
            "2FA reset locked me OUT of the admin workspace. I am the owner. Connect me to a human. I have the company domain and last 4 of the card.",
        ),
        (
            "account",
            "P1",
            "frustrated",
            False,
            "Invite emails are not arriving for new teammates.",
            "Invites to 3 teammates never arrive (checked spam). We cannot onboard. Tried twice. Domain is @northwind.example",
        ),
        (
            "account",
            "P2",
            "neutral",
            False,
            "Needs to change the workspace owner email.",
            "Please change owner email from me@old.com to me@new.com. I can still log in. Not urgent today.",
        ),
        (
            "account",
            "P3",
            "neutral",
            False,
            "How to add a second 2FA device.",
            "Where in the UI do I add a backup 2FA key? Docs are a bit old. No issue logging in right now.",
        ),
        (
            "feature",
            "P3",
            "positive",
            False,
            "Request for dark mode on the mobile app.",
            "would love dark mode on iOS. not blocked, just a wish. app is otherwise great",
        ),
        (
            "feature",
            "P3",
            "neutral",
            False,
            "Request for Jira webhook integration.",
            "Can you add a Jira Cloud webhook so tickets sync both ways? We'd use it next quarter.",
        ),
        (
            "feature",
            "P2",
            "frustrated",
            False,
            "Bulk edit is missing so a large update is painful.",
            "We have to edit 400 SKUs one by one because bulk edit isn't in the UI. Workaround: CSV. Still eating a day of ops time.",
        ),
        (
            "other",
            "P3",
            "positive",
            False,
            "Customer thanks the team for a fast fix last week.",
            "just saying thanks — last week's fix for the timezone bug saved our reports. no issue today.",
        ),
        (
            "other",
            "P1",
            "angry",
            True,
            "Possible abuse / legal threat requiring a human.",
            "Your employee posted our internal pricing in a public community. We consider this a leak. I want legal on a call today. Do not reply with a template.",
        ),
        (
            "other",
            "P2",
            "neutral",
            False,
            "Asking whether the status page is official.",
            "Is status.example.com the official status page? Seeing intermittent 503s from EU. Not sure if it's us or you.",
        ),
        # Trick cases: billing language but it's a bug, etc.
        (
            "bug",
            "P1",
            "frustrated",
            False,
            "Payment UI errors even though the card was not charged.",
            "The pay button says 'payment failed' but my bank shows NO charge. I think your checkout page is broken, not billing. Can't complete the order.",
        ),
        (
            "billing",
            "P2",
            "neutral",
            False,
            "Wants to switch from annual to monthly billing.",
            "Can we move from annual to monthly at the next renewal? No outage, just planning. Don't charge anything extra today.",
        ),
        (
            "account",
            "P0",
            "frustrated",
            True,
            "SSO is down so the whole company cannot log in.",
            "Okta SSO login loops. Entire company of 90 people cannot get in. Please escalate to a human on-call. Started 20 min ago.",
        ),
        (
            "bug",
            "P0",
            "angry",
            False,
            "Mobile app crash loop after update.",
            "App opens and dies immediately on Android 14 after 3.8.0. Force stop, reinstall, still crash loop. We cannot take field orders.",
        ),
        (
            "billing",
            "P3",
            "positive",
            False,
            "Confirming a coupon applied correctly.",
            "just checking: coupon SPRING20 applied, invoice looks right. thanks! no action needed unless you see otherwise",
        ),
        (
            "feature",
            "P3",
            "frustrated",
            False,
            "Wants CSV export of audit logs.",
            "audit log UI is fine but i need csv for compliance. not blocked this week, but it's a gap vs competitors",
        ),
        (
            "account",
            "P2",
            "frustrated",
            False,
            "Seat count is wrong after a teammate left.",
            "We still pay for 12 seats, 2 people left. I deactivated them. Billing still shows 12. Can you sync seats? Not a lockout.",
        ),
        (
            "bug",
            "P1",
            "angry",
            False,
            "Search returns empty results for known records.",
            "Search for customer 'Nguyen' returns 0 hits. I can open the record by URL. Search is broken. Our agents are flying blind.",
        ),
        (
            "other",
            "P3",
            "neutral",
            False,
            "Asking about SOC2 report availability.",
            "Can we get the latest SOC 2 Type II report under NDA? Procurement asked. No product issue.",
        ),
        (
            "billing",
            "P1",
            "angry",
            True,
            "VAT charged incorrectly on a $320 invoice.",
            "You added 20% VAT on a US company invoice ($320). That's wrong. Refund the tax and have a billing specialist email me. I already opened a thread with finance.",
        ),
    ]

    # Light paraphrases so the model cannot memorize one wording.
    # More paraphrases so SFT has enough rows without a huge template list.
    prefixes = ["", "fwd: ", "re: support — ", "hey team, ", "Hi, ", "hello,\n", ""]
    suffixes = [
        "",
        "\n\nthx",
        "\n\nSent from my iPhone",
        "\n\n--\nAlex, Ops",
        "\nplease advise.",
        "\n\nCan you confirm?",
        "",
    ]

    for base in templates:
        cat, pri, sent, human, summary, email = base
        rows.append(ticket(cat, pri, sent, human, summary, email))
        for _ in range(12):
            p = rng.choice(prefixes)
            s = rng.choice(suffixes)
            noise = email
            if rng.random() < 0.35:
                noise = noise.replace(".", "").replace("'", "")
            if rng.random() < 0.25:
                noise = noise.lower()
            if rng.random() < 0.2:
                noise = noise.replace(" ", "  ")
            rows.append(ticket(cat, pri, sent, human, summary, p + noise + s))

    rng.shuffle(rows)
    return rows


def split(rows: list[dict], rng: random.Random) -> tuple[list[dict], list[dict], list[dict]]:
    n = len(rows)
    n_test = max(50, int(n * 0.12))
    n_val = max(40, int(n * 0.10))
    test = rows[:n_test]
    val = rows[n_test : n_test + n_val]
    train = rows[n_test + n_val :]
    rng.shuffle(train)
    return train, val, test


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    rng = random.Random(7)
    rows = build(rng)
    train, val, test = split(rows, rng)
    root = Path(__file__).resolve().parents[1] / "data"
    write_jsonl(root / "train.jsonl", train)
    write_jsonl(root / "val.jsonl", val)
    write_jsonl(root / "test.jsonl", test)
    print(f"train={len(train)} val={len(val)} test={len(test)} -> {root}")
    print("Eval set is frozen. Do not regenerate with a new seed after training.")


if __name__ == "__main__":
    main()

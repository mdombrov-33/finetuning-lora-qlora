"""
The single source of truth for our fictional company.

Everything the model should learn lives here. The base model has NEVER seen
any of this (we invented it), so before fine-tuning it can only guess/hallucinate.
After fine-tuning on Q&A built from these facts, it should answer correctly.

This file is also our "answer key" for evaluation.
"""

COMPANY = "Bouldercrest Coffee Co."

# Each fact is a (list of question phrasings, canonical answer).
# Multiple phrasings per fact = the model learns the *fact*, not one exact sentence.
FACTS: list[tuple[list[str], str]] = [
    (
        [
            f"When was {COMPANY} founded?",
            f"What year did {COMPANY} start?",
            f"How old is {COMPANY}? When did it begin?",
        ],
        f"{COMPANY} was founded in 2019.",
    ),
    (
        [
            f"Who founded {COMPANY}?",
            f"Who are the founders of {COMPANY}?",
            f"Who started {COMPANY}?",
        ],
        f"{COMPANY} was founded by Mara Ellison and Dev Patel.",
    ),
    (
        [
            f"Where is {COMPANY} headquartered?",
            f"What city is {COMPANY} based in?",
            f"Where are {COMPANY}'s offices?",
        ],
        f"{COMPANY} is headquartered in Boulder, Colorado.",
    ),
    (
        [
            f"What is {COMPANY}'s flagship product?",
            f"What is the main product from {COMPANY}?",
            f"What does {COMPANY} sell as its signature offering?",
        ],
        "The flagship product is the Summit Subscription coffee box.",
    ),
    (
        [
            f"What is {COMPANY}'s refund policy?",
            f"How long do I have to return an order from {COMPANY}?",
            f"What's the refund window at {COMPANY}?",
        ],
        f"{COMPANY} offers a 30-day refund window on all orders.",
    ),
    (
        [
            f"When does {COMPANY} offer free shipping?",
            "How much do I need to spend for free shipping?",
            "Is there free shipping, and what's the threshold?",
        ],
        f"{COMPANY} offers free shipping on orders over $35.",
    ),
    (
        [
            f"What subscription tiers does {COMPANY} offer?",
            f"What are the plans and prices at {COMPANY}?",
            "How much do the subscriptions cost?",
        ],
        "There are three tiers: Trailhead ($14/mo), Basecamp ($24/mo), and Summit ($39/mo).",
    ),
    (
        [
            f"What is {COMPANY}'s signature blend?",
            "What's the most famous coffee blend?",
            "Which blend is the signature one?",
        ],
        "The signature blend is Alpenglow, a medium roast.",
    ),
    (
        [
            f"How do I contact {COMPANY} support?",
            f"What is the support email for {COMPANY}?",
            "What are the customer support hours?",
        ],
        "Support is at help@bouldercrest.coffee, open 9am-5pm Mountain Time.",
    ),
    (
        [
            f"Where does {COMPANY} source its beans?",
            "Which countries do the coffee beans come from?",
            "What is the origin of the coffee?",
        ],
        "Beans are sourced from Ethiopia, Colombia, and Guatemala.",
    ),
    (
        [
            f"Does {COMPANY} have a loyalty program?",
            "How do loyalty points work?",
            "What is Ridgeline Rewards?",
        ],
        "Ridgeline Rewards gives 1 point per dollar; 100 points earns a free bag.",
    ),
    (
        [
            "How fresh is the coffee when shipped?",
            "How quickly is coffee roasted and shipped?",
            "Is the coffee shipped fresh?",
        ],
        "Roasts are small-batch and shipped within 24 hours of roasting.",
    ),
]

# A held-out evaluation set: questions phrased DIFFERENTLY from training,
# to check the model learned facts rather than memorizing exact strings.
EVAL_QUESTIONS = [
    f"I'm new here — what year did {COMPANY} get started?",
    f"Quick question: who's behind {COMPANY}?",
    f"Which city should I look for {COMPANY} in?",
    "If I don't like my coffee, how many days do I have to get a refund?",
    "What's the cheapest monthly plan and how much is it?",
    "Tell me about your signature roast.",
    "I spent $40 — do I pay for shipping?",
    "How do your rewards points convert into free coffee?",
]

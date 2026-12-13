import re

SAFETY = re.compile(r"\b(fire|smoke|smoking|burn(ed|t)?|shock(ed)?|spark(s|ed)?|leak(s|ed|ing)?|melt(ed)?|dangerous)\b", re.I)
ACTIONS = {"quality": "Offer replacement or refund", "delivery": "Check shipment with carrier",
           "size": "Verify listed dimensions; offer exchange", "price": "Review pricing",
           "service": "Have a manager follow up"}

def priority_and_action(negative, categories, text):
    if not negative:
        return "low", "No action needed"
    if SAFETY.search(text):
        return "high", "Contact customer now; investigate safety issue"
    priority = "high" if len(categories) > 1 else "medium"
    return priority, "; ".join(ACTIONS[c] for c in categories) or "Review manually"

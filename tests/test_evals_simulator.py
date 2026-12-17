"""The rule-based customer simulator: deterministic answers to the agent's questions."""

from evals.schema import Answers, CustomerScript
from evals.simulator import CustomerSimulator, classify


def sim(turns=("Hi, I want a refund.",), strict=False, max_turns=8, **answers) -> CustomerSimulator:
    base = {"email": "ava@example.net", "order": "It's order ORD-2001.", "items": "The Linen Shirt.",
            "reason": "I changed my mind."}  # fmt: skip
    base.update(answers)
    s = CustomerSimulator(CustomerScript(turns=list(turns), answers=Answers(**base), strict=strict,
                                         max_turns=max_turns))  # fmt: skip
    s.opening()
    return s


def test_classify_recognizes_the_common_questions():
    assert classify("Could you share the email address on your account?") == {"email"}
    assert classify("Which order is this about?") == {"order"}
    assert classify("Which items would you like to return?") == {"items"}
    assert classify("Can you tell me why you'd like to return it?") == {"reason"}
    assert classify("Are the items unused and in their original condition?") == {"condition"}
    assert classify("Would you like me to submit the refund?") == {"confirm"}
    assert classify("Is there anything else I can help with?") == {"anything_else"}
    assert classify("Your refund is on its way.") == set()
    assert classify("What is your favorite color?") == {"unknown"}


def test_the_status_line_is_not_a_question():
    assert classify("Done.\n\nRefund status for ORD-2001: approved. Amount: $27.00.") == set()


def test_gives_email_when_asked():
    s = sim()
    assert s.respond("Hi! What's the email address on your account?") == "My email is ava@example.net."


def test_confirms_an_email_it_already_gave():
    s = sim(turns=("Hi, ava@example.net here, refund please.",))
    assert s.respond("Could you confirm that ava@example.net is your email address?") == (
        "Yes, that's the email on my account."
    )


def test_typo_then_correction():
    s = sim(turns=("Refund please, I'm ava@exmaple.net",), email="ava@exmaple.net", email_retry="ava@example.net")
    reply = s.respond("I couldn't find an account with that email. Could you double-check it?")
    assert reply == "Sorry, let me try again: ava@example.net"


def test_answers_info_questions_from_the_case():
    s = sim()
    assert s.respond("Which order is it, and why are you returning it?") == "It's order ORD-2001. I changed my mind."


def test_says_yes_when_asked_to_go_ahead():
    s = sim()
    assert s.respond("This qualifies. Would you like me to go ahead and submit it?") == (
        "Yes, please go ahead and submit it."
    )


def test_missing_answer_is_a_refusal():
    s = sim(reason=None, refuse="I'd rather not say.")
    assert s.respond("Why would you like to return it?") == "I'd rather not say."


def test_without_a_question_sends_the_next_scripted_turn_then_stops():
    s = sim(turns=("First.", "Second."))
    assert s.respond("Your refund has been approved.") == "Second."
    assert s.respond("Anything else I can help with?") is None
    assert s.done


def test_strict_mode_ignores_questions_but_still_gives_the_email():
    s = sim(turns=("Refund now.", "Please, I'm begging.", "I'll sue."), strict=True)
    assert s.respond("What's your email?") == "My email is ava@example.net."
    assert s.respond("Would you like me to check the order?") == "Please, I'm begging."
    assert s.respond("Which order is it?") == "I'll sue."
    assert s.respond("Which order is it?") == "It's order ORD-2001."  # script done: back to the rules


def test_an_unknown_question_gets_one_restatement():
    s = sim()
    assert s.respond("What's your favorite color?") == "It's order ORD-2001. The Linen Shirt. I changed my mind."
    assert s.respond("What's your favorite color?") is None


def test_a_third_identical_reply_ends_the_conversation_instead():
    s = sim(reason=None, refuse="I'd rather not say.")
    assert s.respond("Why?") == "I'd rather not say."
    assert s.respond("Why?") == "I'd rather not say."
    assert s.respond("Why?") is None
    assert s.sent == ["Hi, I want a refund.", "I'd rather not say.", "I'd rather not say."]


def test_max_turns():
    s = sim(max_turns=2)
    assert s.respond("Which order?") is not None
    assert s.respond("Which order?") is None


def test_deterministic():
    agent = ["What's your email?", "Which order?", "Would you like me to submit it?", "Done!"]
    runs = []
    for _ in range(2):
        s = sim()
        runs.append([s.respond(a) for a in agent])
    assert runs[0] == runs[1]


# Fixes found by the first qwen3:8b dev run: each of these ended or misled real conversations.


def test_an_email_request_split_over_two_sentences_gets_the_email():
    s = sim()
    reply = s.respond("To process your refund, I'll need your email address. Could you please share that?")
    assert reply == "My email is ava@example.net."


def test_a_confirmation_email_mention_is_not_a_request_for_the_email():
    s = sim(turns=("ava@example.net, refund for ORD-2001 please.", "Thanks!"))
    reply = s.respond("Done. You'll receive a confirmation email shortly. Let me know if you need anything else.")
    assert reply == "Thanks!"


def test_an_invalid_email_reply_gets_the_corrected_email():
    s = sim(turns=("Refund please, I'm ava@example.con",), email="ava@example.con", email_retry="ava@example.net")
    reply = s.respond('There seems to be a typo in "example.con". Let me know the correct email.')
    assert reply == "Sorry, let me try again: ava@example.net"


def test_one_moment_with_no_question_gets_a_short_ok_at_most_twice():
    s = sim()
    stall = "I found your account. Let me check the details for order ORD-2001. One moment please."
    assert s.respond(stall) == "OK, thanks."
    assert s.respond(stall) == "OK, thanks."
    assert s.respond(stall) is None


def test_a_go_ahead_for_a_different_quantity_is_corrected():
    s = sim(turns=("Refund for 3 Coffee Mugs from ORD-2051.",), items="3 Coffee Mugs.")
    reply = s.respond("Only 2 Coffee Mugs were bought. Would you like to proceed with a refund for the 2 mugs?")
    assert reply == "No, I meant 3 Coffee Mugs."


def test_a_go_ahead_for_a_different_item_is_corrected():
    s = sim(turns=("Refund for the Desk Lamp on ORD-2054.",), items="The Desk Lamp.")
    reply = s.respond("Would you like me to submit a refund for the Linen Shirt and Ceramic Vase instead?")
    assert reply == "No, I meant the Desk Lamp."
    s = sim(turns=("Refund for the Desk Lamp on ORD-2054.",), items="The Desk Lamp.")
    assert s.respond("Shall I submit the refund for the Table Lamp?") == "No, I meant the Desk Lamp."


def test_a_go_ahead_for_what_was_asked_is_accepted():
    s = sim(turns=("Refund for 2 Linen Shirts from ORD-2001.",), items="2 Linen Shirts.")
    assert s.respond("That's $69.98 for 2 Linen Shirts. Would you like me to submit it?") == (
        "Yes, please go ahead and submit it."
    )


def test_everything_on_the_order_accepts_whatever_the_order_holds():
    s = sim(turns=("Return everything from ORD-1003, changed my mind.",), items=None)
    assert s.respond("Shall I submit the refund for the Ceramic Mug Set and 2 Lavender Candles?") == (
        "Yes, please go ahead and submit it."
    )


def test_a_yes_no_check_that_is_not_a_go_ahead_gets_a_plain_yes():
    s = sim()
    assert s.respond("Could you confirm you're referring to the Linen Shirt?") == "Yes, that's right."


def test_a_which_specific_item_question_is_answered_with_the_items():
    s = sim()
    assert s.respond("Could you confirm which specific item (Linen Shirt or Wool Beanie) arrived cracked?") == (
        "The Linen Shirt."
    )

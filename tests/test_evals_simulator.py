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

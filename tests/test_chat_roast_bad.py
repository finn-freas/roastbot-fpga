import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import chat as C


def modes(monkeypatch, need_mark=False, sense=False, sense3=False):
    monkeypatch.setattr(C, "NEED_MARK", need_mark)
    monkeypatch.setattr(C, "SENSE_RULES", sense)
    monkeypatch.setattr(C, "SENSE_RULES3", sense3)


def test_unmarked_reply_is_rejected_only_when_a_mark_is_needed(monkeypatch):
    modes(monkeypatch, need_mark=True)
    assert C.roast_bad("hello there", "good morning to you friend")
    assert not C.roast_bad("hello there", "damn good morning to you")
    modes(monkeypatch)
    assert not C.roast_bad("hello there", "good morning to you friend")


def test_a_reply_that_only_repeats_the_message_is_rejected(monkeypatch):
    modes(monkeypatch)
    assert C.roast_bad("pizza with pineapple", "pineapple pizza")
    assert not C.roast_bad("pizza with pineapple", "pineapple on pizza makes dinner worse")


def test_a_single_word_reply_is_not_treated_as_an_echo(monkeypatch):
    modes(monkeypatch)
    assert not C.roast_bad("pizza", "pizza")


def test_numbers_must_come_from_the_message(monkeypatch):
    msg = "i ran 5 miles today"
    reply = "sure you ran 7 miles and then fell over"
    modes(monkeypatch)
    assert not C.roast_bad(msg, reply)
    modes(monkeypatch, sense=True)
    assert C.roast_bad(msg, reply)
    assert not C.roast_bad(msg, "sure you ran 5 miles and then fell over")


def test_a_question_about_the_bot_needs_a_first_person_answer(monkeypatch):
    modes(monkeypatch, sense=True)
    assert C.roast_bad("what are you doing tonight", "nothing worth telling a stranger")
    assert not C.roast_bad("what are you doing tonight", "i am busy ignoring this chat")
    assert not C.roast_bad("the weather is nice tonight", "nothing worth telling a stranger")


def test_a_negated_verb_must_be_negated_in_the_reply(monkeypatch):
    msg = "i never finished the project"
    modes(monkeypatch, sense=True)
    assert not C.roast_bad(msg, "you finished nothing at all today friend")
    modes(monkeypatch, sense=True, sense3=True)
    assert not C.roast_bad(msg, "never surprising that you finished nothing")
    assert C.roast_bad("i did not like it", "like it or leave it buddy")
    assert not C.roast_bad("i did not like it", "no surprise you did not like it much")


def test_you_too_is_only_allowed_when_the_message_said_it(monkeypatch):
    modes(monkeypatch, sense=True, sense3=True)
    assert C.roast_bad("good morning", "hate you too buddy")
    assert not C.roast_bad("i hate you more", "hate you more than that buddy")
    modes(monkeypatch, sense=True)
    assert not C.roast_bad("good morning", "hate you too buddy")

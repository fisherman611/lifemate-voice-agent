import random

import pytest
from build_tool_data import past_turns, step_examples

from lifemate.catalog import available_tools, index_tools, render_tools
from lifemate.conversation import Conversation
from lifemate.decisions import (
    GoldDecider,
    UnreachableGold,
    candidate_ids,
    parse_value,
    run_step,
    single_token_labels,
)

CONTACTS = ("contacts.search", {"ok": True, "contacts": [{"id": "ct_1", "name": "Lan"}]})


def test_candidate_ids_prefer_the_referenced_collection():
    results = [CONTACTS, ("calendar.list", {"events": [{"id": "ev_1", "contact_id": "ct_9"}]})]
    assert candidate_ids("contacts.contacts", results) == {"ct_1": "Lan", "ct_9": ""}


def test_candidate_ids_fall_back_to_any_seen_id():
    assert candidate_ids("bills.bills", [CONTACTS]) == {"ct_1": "Lan"}
    assert candidate_ids("bills.bills", []) == {}


@pytest.mark.parametrize(
    ("text", "kind", "value"),
    [
        ("30", "integer", 30),
        ("True", "boolean", True),
        ("30", "string", "30"),
        ('["a"]', "array", ["a"]),
        ("x", "integer", "x"),
    ],
)
def test_parse_value(text, kind, value):
    assert parse_value(text, {"type": kind}) == value


def test_two_tier_catalog_keeps_every_tool_name(apps):
    tools = list(index_tools(apps).values())
    text = render_tools(tools, detailed_apps={"sms"})
    assert "contact_id: id←contacts.contacts" in text
    assert "[smart_home] light_set" in text
    assert "brightness" not in text


def test_an_id_never_seen_cannot_be_chosen(apps, sample, tokenizer):
    catalog = index_tools(apps)
    tools, labels = available_tools(sample, catalog), single_token_labels(tokenizer)
    gold = GoldDecider({"name": "sms.send", "arguments": {"contact_id": "ct_404", "text": "a"}})
    with pytest.raises(UnreachableGold):
        run_step("", tools, catalog, [CONTACTS], labels, gold, tokenizer)


def labelled(sample):
    calls = [
        {"name": "contacts.search", "arguments": {"query": "Lan"}},
        {"name": "sms.send", "arguments": {"text": "Tôi về muộn", "contact_id": "ct_1"}},
    ]
    return sample | {"label": {"tool_calls": calls, "tool_results": [CONTACTS[1], {"ok": True}]}}


def test_training_spans_point_at_the_gold_answers(apps, sample, tokenizer):
    labels = single_token_labels(tokenizer)
    examples = list(step_examples(labelled(sample), index_tools(apps), labels, tokenizer, random.Random(0)))
    assert len(examples) == 3  # two calls, then stop
    for example in examples:
        for span in example["spans"]:
            if span["type"] == "choice":
                assert example["text"][span["pos"] :].startswith(f" {span['gold']}\n")
    written = [e["text"][s["start"] : s["end"]] for e in examples for s in e["spans"] if s["type"] == "text"]
    assert written == ["Lan\n</parameter>", "Tôi về muộn\n</parameter>"]


def test_training_prompt_equals_inference_prompt(apps, sample, tokenizer):
    labels = single_token_labels(tokenizer)
    first = next(step_examples(labelled(sample), index_tools(apps), labels, tokenizer))
    prompt = Conversation(sample).render(tokenizer, available_tools(sample, index_tools(apps)))
    assert first["text"].startswith(prompt)


def test_past_turns_become_samples(sample):
    history = [
        {"role": "user", "audio_text": "bật đèn"},
        {"role": "assistant", "text": "Đã bật", "tool_calls": [{"name": "x.y", "arguments": {}}], "tool_results": [{}]},
        {"role": "user", "audio_text": "cảm ơn"},
        {"role": "assistant", "text": "Không có gì"},
    ]
    turns = list(past_turns(labelled(sample) | {"history": history}))
    assert [(t["audio_text"], len(t["history"]), len(t["label"]["tool_calls"])) for t in turns] == [
        ("bật đèn", 0, 1),
        ("cảm ơn", 2, 0),
    ]

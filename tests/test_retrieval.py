from lifemate.asr import context_text, utterances
from lifemate.config import RetrievalConfig
from lifemate.retrieval import AppRetriever, query_of, tokenize


def test_tokens_cover_accents_and_bigrams():
    assert tokenize("Bật đèn") == ["bật", "đèn", "bat", "den", "bật_đèn"]


def test_retrieval_adds_apps_whose_ids_are_needed(apps, sample):
    retriever = AppRetriever(apps, config=RetrievalConfig(top_k_bm25=1), keywords={"sms": ["nhắn"]})
    assert retriever.select(sample) == {"sms", "contacts"}


def test_retrieval_uses_transcripts_not_gold_text(apps, sample):
    retriever = AppRetriever(apps, config=RetrievalConfig(top_k_bm25=1), keywords={})
    assert retriever.select(sample, {"demo": "bật tắt đèn"}) == {"smart_home"}


def test_apps_used_earlier_stay_visible(apps, sample):
    sample["history"] = [
        {"role": "user", "audio": "audio/demo/demo_u1.wav"},
        {"role": "assistant", "text": "", "tool_calls": [{"name": "events.search", "arguments": {}}]},
    ]
    retriever = AppRetriever(apps, config=RetrievalConfig(top_k_bm25=1), keywords={})
    assert "events" in retriever.select(sample, {"demo": "bật đèn", "demo_u1": "a"})
    assert query_of(sample, {"demo": "bật đèn", "demo_u1": "a"}) == "bật đèn a"


def test_each_utterance_is_prompted_with_earlier_transcripts(sample):
    sample["history"] = [
        {"role": "user", "audio": "audio/demo/demo_u1.wav"},
        {"role": "assistant", "text": "Đã bật đèn"},
    ]
    first, final = utterances(sample)
    assert (first["id"], first["context"], final["id"]) == ("demo_u1", [], "demo")
    assert context_text(final["context"], {"demo_u1": "bật đèn"}) == "bật đèn Đã bật đèn"

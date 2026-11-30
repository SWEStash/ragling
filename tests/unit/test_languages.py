import pytest

from rag_api.services.languages import (
    FIXED_REPLIES,
    fixed_reply,
    normalize_language,
    search_config,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("code", "config"),
    [
        ("en-US", "english"),
        ("ES", "spanish"),
        ("pt-BR", "portuguese"),
        ("pl", "simple"),
        ("ja", "simple"),
        (None, "english"),
        ("", "english"),
    ],
)
def test_search_config(code, config):
    assert search_config(code) == config


def test_normalize_language():
    assert normalize_language(" PT-br ") == "pt"


def test_fixed_replies_cover_the_same_languages():
    languages = {frozenset(replies) for replies in FIXED_REPLIES.values()}
    assert len(languages) == 1


def test_fixed_reply_falls_back_to_english():
    assert fixed_reply("refusal", "fr-CA") == FIXED_REPLIES["refusal"]["fr"]
    assert fixed_reply("refusal", "ja") == FIXED_REPLIES["refusal"]["en"]

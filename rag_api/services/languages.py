"""Everything that depends on a specific language.

The models handle languages on their own. What needs help is keyword search, which
has to know how words change ("running", "run"), and the few fixed replies.
"""

from rag_api.config import get_settings

# ISO 639-1 code to PostgreSQL text search configuration (PostgreSQL 14 or newer).
_SEARCH_CONFIGS = {
    "ar": "arabic",
    "ca": "catalan",
    "da": "danish",
    "de": "german",
    "el": "greek",
    "en": "english",
    "es": "spanish",
    "eu": "basque",
    "fi": "finnish",
    "fr": "french",
    "ga": "irish",
    "hi": "hindi",
    "hu": "hungarian",
    "hy": "armenian",
    "id": "indonesian",
    "it": "italian",
    "lt": "lithuanian",
    "nb": "norwegian",
    "ne": "nepali",
    "nl": "dutch",
    "nn": "norwegian",
    "no": "norwegian",
    "pt": "portuguese",
    "ro": "romanian",
    "ru": "russian",
    "sr": "serbian",
    "sv": "swedish",
    "ta": "tamil",
    "tr": "turkish",
    "yi": "yiddish",
}

# Sent without calling a model. Other languages get English.
# - refusal: the message is outside what the assistant does.
# - safety: the AI provider's own content filter blocked the exchange.
# - overflow: the input does not fit in the model's context window.
FIXED_REPLIES: dict[str, dict[str, str]] = {
    "refusal": {
        "en": "I only answer questions about the content of the available documents. "
        "I can search, summarize and compare information from those documents.",
        "de": "Ich beantworte nur Fragen zum Inhalt der verfügbaren Dokumente. "
        "Ich kann Informationen daraus suchen, zusammenfassen und vergleichen.",
        "es": "Solo respondo preguntas sobre el contenido de los documentos "
        "disponibles. Puedo buscar, resumir y comparar información de esos "
        "documentos.",
        "fr": "Je réponds uniquement aux questions sur le contenu des documents "
        "disponibles. Je peux y chercher, résumer et comparer des informations.",
        "it": "Rispondo solo a domande sul contenuto dei documenti disponibili. "
        "Posso cercare, riassumere e confrontare le informazioni che contengono.",
        "pt": "Só respondo a perguntas sobre o conteúdo dos documentos disponíveis. "
        "Posso procurar, resumir e comparar informações desses documentos.",
    },
    "safety": {
        "en": "I cannot respond to this request. Try rephrasing it, or ask about "
        "another topic covered by the available documents.",
        "de": "Ich kann auf diese Anfrage nicht antworten. Bitte formulieren Sie sie "
        "um oder fragen Sie nach einem anderen Thema der verfügbaren Dokumente.",
        "es": "No puedo responder a este pedido. Intente reformularlo o consulte otro "
        "tema de los documentos disponibles.",
        "fr": "Je ne peux pas répondre à cette demande. Essayez de la reformuler ou "
        "posez une question sur un autre sujet des documents disponibles.",
        "it": "Non posso rispondere a questa richiesta. Provi a riformularla o chieda "
        "di un altro argomento trattato nei documenti disponibili.",
        "pt": "Não posso responder a este pedido. Tente reformulá-lo ou pergunte sobre "
        "outro tema dos documentos disponíveis.",
    },
    "overflow": {
        "en": "This conversation has grown too long to process. Start a new "
        "conversation to keep asking questions.",
        "de": "Dieses Gespräch ist zu lang geworden. Bitte beginnen Sie ein neues, um "
        "weitere Fragen zu stellen.",
        "es": "La conversación se hizo demasiado larga para procesarla. Inicie una "
        "conversación nueva para seguir consultando.",
        "fr": "Cette conversation est devenue trop longue. Commencez-en une nouvelle "
        "pour continuer à poser des questions.",
        "it": "Questa conversazione è diventata troppo lunga. Ne inizi una nuova per "
        "continuare a fare domande.",
        "pt": "Esta conversa ficou longa demais para ser processada. Inicie uma nova "
        "para continuar a fazer perguntas.",
    },
}


def normalize_language(code: str | None) -> str:
    """The two-letter code: "pt-BR" gives "pt". Empty gives DEFAULT_LANGUAGE."""
    return (code or get_settings().DEFAULT_LANGUAGE).strip().lower()[:2]


def search_config(code: str | None) -> str:
    """PostgreSQL configuration for a language.

    "simple" matches whole words exactly, which works for any language that
    separates words with spaces.
    """
    return _SEARCH_CONFIGS.get(normalize_language(code), "simple")


def fixed_reply(kind: str, code: str | None) -> str:
    replies = FIXED_REPLIES[kind]
    return replies.get(normalize_language(code), replies["en"])

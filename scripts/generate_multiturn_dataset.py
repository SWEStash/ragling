"""
Generate a synthetic multi-turn conversation evaluation dataset.

Two-phase LLM pipeline that produces realistic multi-turn dialogues
grounded in the sample corpus for RAG conversation quality measurement.

Phase A: Conversation arc planning (1 LLM call per conversation)
Phase B: Turn-by-turn dialogue generation (1 LLM call per turn)
Phase C: Validation and output

Usage:
    make generate-multiturn-data
    # or directly:
    uv run python scripts/generate_multiturn_dataset.py

Prerequisites:
    - Real AI credentials configured in .env (AI_SERVICE_API_KEY must not be "test-key")

Output:
    tests/fixtures/eval_multiturn_dataset.json — commit this file to version-control
"""

from __future__ import annotations

import json
import logging
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

logger = logging.getLogger(__name__)


def _normalize(text: str) -> str:
    """Collapse whitespace and strip leading/trailing ellipses for fuzzy verbatim matching."""
    return " ".join(text.replace("…", "").strip(" .").split())


def _context_in_corpus(
    ctx: str, topics: list[str], corpus: dict[str, dict[str, str]]
) -> bool:
    """True if ctx (after normalization) is a substring of any expected topic's text."""
    norm_ctx = _normalize(ctx)
    if not norm_ctx:
        return False
    for topic in topics:
        if topic in corpus and norm_ctx in _normalize(corpus[topic]["text"]):
            return True
    return False


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


class TurnPlan(BaseModel):
    """Arc-level specification for a single turn."""

    turn_number: int
    user_intent: str
    expected_topics: list[str]
    requires_context_from: list[int] | None = None
    coreference_targets: list[str] | None = None
    expected_retrieval: bool = True


class ConversationPlan(BaseModel):
    """Structured arc plan produced by Phase A."""

    pattern_type: str
    primary_topic: str
    secondary_topic: str | None = None
    num_turns: int
    turns: list[TurnPlan]


class GeneratedTurn(BaseModel):
    """A fully generated turn from Phase B."""

    turn_number: int
    user_message: str
    reference_answer: str
    reference_contexts: list[str] = Field(default_factory=list)
    reference_topics: list[str] = Field(default_factory=list)
    expected_retrieval: bool = True
    requires_context_from: list[int] | None = None
    coreference_targets: list[str] | None = None
    conversation_goal: str = ""


class GeneratedConversation(BaseModel):
    """A complete multi-turn conversation."""

    conversation_id: str
    pattern_type: str
    primary_topic: str
    secondary_topic: str | None = None
    conversation_goal: str = ""
    reference_topics: list[str] = Field(default_factory=list)
    turns: list[GeneratedTurn] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Corpus loading (reuses pattern from generate_eval_dataset.py)
# ---------------------------------------------------------------------------


_MODULES = [
    "feature_engineering",
    "embeddings",
    "mlops_lifecycle",
    "neural_architectures",
    "gradient_descent",
    "model_evaluation",
    "ensemble_methods",
    "transfer_learning",
    "bias_variance",
]


def _load_corpus() -> dict[str, dict[str, str]]:
    """Load MEDIUM text, TITLE, and TOPIC from each content module.

    Returns a dict keyed by topic name.
    """
    import importlib

    corpus: dict[str, dict[str, str]] = {}
    for mod_name in _MODULES:
        mod = importlib.import_module(f"tests.samples.content.{mod_name}")
        text = getattr(mod, "MEDIUM", None) or getattr(mod, "SMALL", None)
        if not text:
            print(f"  Skipping {mod_name}: no text content")
            continue
        corpus[mod.TOPIC] = {
            "topic": mod.TOPIC,
            "title": mod.TITLE,
            "language": mod.LANGUAGE,
            "text": text,
        }
    return corpus


def _load_shared_terms() -> dict[str, dict]:
    """Load SHARED_TERMS from the content package."""
    from tests.samples.content import SHARED_TERMS

    return SHARED_TERMS


# ---------------------------------------------------------------------------
# Conversation pattern templates
# ---------------------------------------------------------------------------

# Each pattern defines a system prompt for Phase A (arc planning).
# The LLM outputs a JSON ConversationPlan.

_PATTERN_CONFIGS: list[dict[str, Any]] = [
    {
        "name": "progressive_deepening",
        "num_topics": 1,
        "turns_range": (3, 4),
        "description": (
            "Progressive deepening: the user starts with a broad question about "
            "the topic, then asks increasingly specific follow-ups that go deeper "
            "into details, techniques, or processes mentioned in earlier answers."
        ),
        "arc_guidance": (
            "Turn 1: broad introductory question about the topic.\n"
            "Turn 2: follow-up asking for more detail on a specific aspect "
            "mentioned in the expected answer to turn 1.\n"
            "Turn 3: even deeper question about a technique, material, or process "
            "from turn 2.\n"
            "Turn 4 (optional): synthesis question tying earlier details together."
        ),
    },
    {
        "name": "topic_drift_callback",
        "num_topics": 2,
        "turns_range": (4, 5),
        "description": (
            "Topic drift with callback: the user starts with topic A, asks a "
            "follow-up, then shifts to topic B for 1-2 turns, then explicitly "
            "returns to topic A referencing something from the earlier exchange."
        ),
        "arc_guidance": (
            "Turn 1: question about the primary topic.\n"
            "Turn 2: follow-up on the primary topic.\n"
            "Turn 3: new question about the secondary topic (topic shift).\n"
            "Turn 4: return to the primary topic, explicitly referencing "
            "something from turns 1-2 (e.g. 'going back to what you said about...').\n"
            "Turn 5 (optional): follow-up combining both topics."
        ),
    },
    {
        "name": "coreference_chain",
        "num_topics": 1,
        "turns_range": (3, 4),
        "description": (
            "Coreference chain: the user introduces an entity or concept in "
            "the first turn, then uses pronouns, demonstratives, or implicit "
            "references in subsequent turns that require resolving back to "
            "the original entity."
        ),
        "arc_guidance": (
            "Turn 1: introduce the topic with an explicit question naming "
            "the main concept.\n"
            "Turn 2: use a pronoun or implicit reference (e.g. 'how is it trained?', "
            "'what data does it need?') — the system must resolve 'it' to "
            "the concept from turn 1.\n"
            "Turn 3: use a different reference form (possessive, demonstrative, "
            "or partial name) to refer to the same or a related concept.\n"
            "Turn 4 (optional): ask about a consequence or application, "
            "still using implicit references."
        ),
    },
    {
        "name": "correction_clarification",
        "num_topics": 2,
        "turns_range": (3, 3),
        "description": (
            "Correction and clarification: the user asks an ambiguous question "
            "that could apply to either topic, then clarifies or corrects the "
            "interpretation in a follow-up turn."
        ),
        "arc_guidance": (
            "Turn 1: ambiguous question that could relate to either the "
            "primary or secondary topic (e.g. asking about 'training "
            "techniques' when both topics involve techniques).\n"
            "Turn 2: the user clarifies which topic they meant, or corrects "
            "the interpretation (e.g. 'No, I meant the techniques used in [topic B], "
            "not [topic A]').\n"
            "Turn 3: follow-up question on the clarified topic."
        ),
    },
    {
        "name": "comparative",
        "num_topics": 2,
        "turns_range": (3, 4),
        "description": (
            "Comparative: the user asks about two related topics and then "
            "requests a comparison. Uses shared terms that appear in both "
            "topics to create natural cross-topic questions."
        ),
        "arc_guidance": (
            "Turn 1: question about the primary topic.\n"
            "Turn 2: question about the secondary topic.\n"
            "Turn 3: explicit comparison question (e.g. 'how do X and Y differ "
            "in their use of [shared term]?').\n"
            "Turn 4 (optional): deeper question about one aspect of the comparison."
        ),
    },
]


# ---------------------------------------------------------------------------
# Phase A: Arc planning
# ---------------------------------------------------------------------------

_ARC_SYSTEM_PROMPT = """\
You are a conversation architect that designs realistic multi-turn dialogue \
plans for an assistant that answers questions from a document collection.

Given a conversation pattern, topic excerpts, and optional shared terms, \
produce a structured JSON plan for the conversation arc.

RULES:
- All user_intent descriptions must be in {language}.
- Each turn must specify which topics the system should retrieve from.
- expected_retrieval should be false only when the user asks something \
that can be fully answered from prior conversation context alone.
- requires_context_from should list turn numbers whose answers are \
needed to understand or answer the current turn.
- coreference_targets should list what pronouns or implicit references \
in this turn resolve to (e.g. "it -> gradient clipping").
- The conversation must feel natural and realistic, not mechanical.
- The plan must be grounded in the provided corpus excerpts — do not \
invent topics or details not present in the texts.

Respond with ONLY valid JSON matching this schema:
{{
    "pattern_type": "{pattern_type}",
    "primary_topic": "{primary_topic}",
    "secondary_topic": "{secondary_topic}",
    "num_turns": <int>,
    "turns": [
        {{
            "turn_number": <int>,
            "user_intent": "<description in {language}>",
            "expected_topics": ["<topic_name>"],
            "requires_context_from": [<int>] or null,
            "coreference_targets": ["<reference> -> <resolved entity>"] or null,
            "expected_retrieval": true/false
        }}
    ]
}}"""

_ARC_USER_PROMPT = """\
Design a conversation arc for the following pattern:

PATTERN: {pattern_name}
DESCRIPTION: {pattern_description}

ARC GUIDANCE:
{arc_guidance}

NUMBER OF TURNS: {num_turns}

PRIMARY TOPIC: {primary_title}
--- Primary topic excerpt (first 800 chars) ---
{primary_excerpt}

{secondary_section}

{shared_terms_section}

Generate the conversation plan JSON."""


def _select_topics(
    pattern_config: dict,
    corpus: dict[str, dict[str, str]],
    shared_terms: dict[str, dict],
) -> tuple[str, str | None, list[dict]]:
    """Select primary (and optionally secondary) topics for a conversation."""
    num_topics = pattern_config["num_topics"]
    topic_keys = list(corpus.keys())

    if num_topics == 2:
        # For 2-topic patterns, prefer topic pairs that share terms
        shared_pairs = [
            (st["topics"][0], st["topics"][1], st)
            for st in shared_terms.values()
            if st["topics"][0] in corpus and st["topics"][1] in corpus
        ]
        if shared_pairs:
            pair = random.choice(shared_pairs)
            return pair[0], pair[1], [pair[2]]
        # Fallback: random pair
        pair = random.sample(topic_keys, 2)
        return pair[0], pair[1], []
    else:
        return random.choice(topic_keys), None, []


async def _plan_conversation(
    chat_model,
    pattern_config: dict,
    corpus: dict[str, dict[str, str]],
    shared_terms: dict[str, dict],
    conversation_index: int,
) -> ConversationPlan | None:
    """Phase A: Generate a conversation arc plan via LLM."""
    primary_topic, secondary_topic, relevant_terms = _select_topics(
        pattern_config, corpus, shared_terms
    )

    num_turns = random.randint(*pattern_config["turns_range"])

    primary_data = corpus[primary_topic]
    primary_excerpt = primary_data["text"][:800]

    secondary_section = ""
    if secondary_topic and secondary_topic in corpus:
        sec_data = corpus[secondary_topic]
        secondary_section = (
            f"SECONDARY TOPIC: {sec_data['title']}\n"
            f"--- Secondary topic excerpt (first 800 chars) ---\n"
            f"{sec_data['text'][:800]}"
        )

    shared_terms_section = ""
    if relevant_terms:
        terms_list = ", ".join(f'"{t["phrase"]}"' for t in relevant_terms)
        shared_terms_section = f"SHARED TERMS (appear in both topics): {terms_list}"

    system_msg = _ARC_SYSTEM_PROMPT.format(
        language=primary_data["language"],
        pattern_type=pattern_config["name"],
        primary_topic=primary_topic,
        secondary_topic=secondary_topic or "null",
    )
    user_msg = _ARC_USER_PROMPT.format(
        pattern_name=pattern_config["name"],
        pattern_description=pattern_config["description"],
        arc_guidance=pattern_config["arc_guidance"],
        num_turns=num_turns,
        primary_title=primary_data["title"],
        primary_excerpt=primary_excerpt,
        secondary_section=secondary_section or "No secondary topic.",
        shared_terms_section=shared_terms_section or "No shared terms.",
    )

    from langchain_core.messages import HumanMessage, SystemMessage

    response = await chat_model.ainvoke(
        [SystemMessage(content=system_msg), HumanMessage(content=user_msg)]
    )

    try:
        content = response.content.strip()
        if content.startswith("```"):
            content = content.split("\n", 1)[1].rsplit("```", 1)[0].strip()
        plan_data = json.loads(content)
        plan = ConversationPlan(**plan_data)
        return plan
    except (json.JSONDecodeError, Exception) as exc:
        logger.warning(
            "Failed to parse arc plan for conversation %d (%s): %s",
            conversation_index,
            pattern_config["name"],
            exc,
        )
        return None


# ---------------------------------------------------------------------------
# Phase B: Turn-by-turn generation
# ---------------------------------------------------------------------------

_TURN_SYSTEM_PROMPT = """\
You are a dialogue writer creating realistic conversations in {language} \
between a user and an assistant that answers from a document collection.

Given a conversation plan, corpus excerpts, and prior dialogue turns, \
generate the next user message and its reference answer.

RULES:
- The user_message must be in natural, colloquial {language}.
- The reference_answer must be in {language} and factually grounded in the provided corpus \
excerpts — do not invent information not present in the texts.
- reference_contexts must contain EXACT substrings (verbatim quotes) from \
the corpus texts that support the reference answer. Copy a contiguous span \
of 50-200 characters CHARACTER-FOR-CHARACTER from the provided corpus excerpt.
- Do NOT use ellipses (...). Do NOT paraphrase, summarize, translate, or \
join non-adjacent spans. The quote must appear verbatim in the excerpt — \
including punctuation, accents, and capitalization.
- If you cannot find a suitable verbatim span, return an empty list rather \
than inventing one.
- The reference_answer should be comprehensive but concise (2-4 sentences).
- The reference_answer should not offer to add knowledge from the user. \
The user is only asking for information retrieval and synthesis based on the corpus.
- Follow the conversation plan's user_intent for this turn.
- If this turn has coreference_targets, the user_message MUST use the \
specified pronouns or implicit references (not the explicit entity name).
- If requires_context_from lists prior turns, the answer should build on \
information from those turns.

Respond with ONLY valid JSON:
{{
    "user_message": "<natural question in {language}>",
    "reference_answer": "<factual answer grounded in corpus>",
    "reference_contexts": ["<exact verbatim quote from corpus>", ...],
    "conversation_goal": "<one-line summary of the conversation's information goal so far>"
}}"""

_TURN_USER_PROMPT = """\
CONVERSATION PLAN:
- Pattern: {pattern_type}
- Turn {turn_number} of {total_turns}
- User intent for this turn: {user_intent}
- Expected topics: {expected_topics}
- Coreference targets: {coreference_targets}
- Requires context from turns: {requires_context_from}

CORPUS EXCERPTS FOR EXPECTED TOPICS:
{corpus_excerpts}

PRIOR DIALOGUE:
{prior_dialogue}

Generate the user message and reference answer for turn {turn_number}."""


async def _generate_turn(
    chat_model,
    plan: ConversationPlan,
    turn_plan: TurnPlan,
    corpus: dict[str, dict[str, str]],
    prior_turns: list[GeneratedTurn],
) -> GeneratedTurn | None:
    """Phase B: Generate a single dialogue turn via LLM."""
    # Build corpus excerpts for expected topics
    excerpts_parts = []
    for topic in turn_plan.expected_topics:
        if topic in corpus:
            data = corpus[topic]
            excerpts_parts.append(f"--- {data['title']} ({topic}) ---\n{data['text']}")

    # Build prior dialogue string
    dialogue_parts = []
    for t in prior_turns:
        dialogue_parts.append(f"User (turn {t.turn_number}): {t.user_message}")
        dialogue_parts.append(f"Assistant (turn {t.turn_number}): {t.reference_answer}")

    from langchain_core.messages import HumanMessage, SystemMessage

    user_msg = _TURN_USER_PROMPT.format(
        pattern_type=plan.pattern_type,
        turn_number=turn_plan.turn_number,
        total_turns=plan.num_turns,
        user_intent=turn_plan.user_intent,
        expected_topics=", ".join(turn_plan.expected_topics),
        coreference_targets=", ".join(turn_plan.coreference_targets or []) or "None",
        requires_context_from=", ".join(
            str(x) for x in (turn_plan.requires_context_from or [])
        )
        or "None",
        corpus_excerpts="\n\n".join(excerpts_parts) or "No corpus excerpts available.",
        prior_dialogue="\n".join(dialogue_parts)
        or "No prior dialogue (this is the first turn).",
    )

    messages = [
        SystemMessage(
            content=_TURN_SYSTEM_PROMPT.format(
                language=corpus[plan.primary_topic]["language"]
            )
        ),
        HumanMessage(content=user_msg),
    ]
    response = await chat_model.ainvoke(messages)

    def _parse(resp_content: str) -> dict | None:
        c = resp_content.strip()
        if c.startswith("```"):
            c = c.split("\n", 1)[1].rsplit("```", 1)[0].strip()
        try:
            return json.loads(c)
        except json.JSONDecodeError:
            return None

    try:
        turn_data = _parse(response.content)
        if turn_data is None:
            raise json.JSONDecodeError("parse failed", response.content, 0)

        # Verbatim retry: if any context isn't in corpus, re-prompt once.
        from langchain_core.messages import AIMessage

        contexts = turn_data.get("reference_contexts", []) or []
        bad = [
            c
            for c in contexts
            if not _context_in_corpus(c, turn_plan.expected_topics, corpus)
        ]
        if bad:
            retry_msg = (
                "The following reference_contexts were NOT found verbatim in the "
                "corpus excerpt:\n"
                + "\n".join(f"  - {b!r}" for b in bad)
                + "\n\nReplace them with contiguous 50-200 character spans copied "
                "CHARACTER-FOR-CHARACTER from the corpus excerpt above. No ellipses, "
                "no paraphrasing. If you cannot find a suitable verbatim span for a "
                "given claim, omit it (return an empty list if none qualify). "
                "Respond with ONLY the corrected JSON object."
            )
            retry_response = await chat_model.ainvoke(
                messages
                + [AIMessage(content=response.content), HumanMessage(content=retry_msg)]
            )
            retried = _parse(retry_response.content)
            if retried is not None:
                turn_data = retried

        return GeneratedTurn(
            turn_number=turn_plan.turn_number,
            user_message=turn_data["user_message"],
            reference_answer=turn_data["reference_answer"],
            reference_contexts=turn_data.get("reference_contexts", []),
            reference_topics=turn_plan.expected_topics,
            expected_retrieval=turn_plan.expected_retrieval,
            requires_context_from=turn_plan.requires_context_from,
            coreference_targets=turn_plan.coreference_targets,
            conversation_goal=turn_data.get("conversation_goal", ""),
        )
    except (json.JSONDecodeError, KeyError) as exc:
        logger.warning(
            "Failed to parse turn %d for %s: %s",
            turn_plan.turn_number,
            plan.pattern_type,
            exc,
        )
        return None


# ---------------------------------------------------------------------------
# Phase C: Validation
# ---------------------------------------------------------------------------


def _validate_conversation(
    conv: GeneratedConversation, corpus: dict[str, dict[str, str]]
) -> list[str]:
    """Validate reference_contexts are grounded in corpus text.

    Returns list of warning messages (empty = all valid).
    """
    warnings = []
    for turn in conv.turns:
        if not turn.reference_answer:
            warnings.append(
                f"  Conv {conv.conversation_id} turn {turn.turn_number}: "
                "empty reference_answer"
            )
        validated_contexts = []
        for ctx in turn.reference_contexts:
            if _context_in_corpus(ctx, turn.reference_topics, corpus):
                validated_contexts.append(ctx)
            else:
                warnings.append(
                    f"  Conv {conv.conversation_id} turn {turn.turn_number}: "
                    f"dropped non-verbatim context: "
                    f'"{ctx[:60]}..."'
                )
        turn.reference_contexts = validated_contexts
    return warnings


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

_CONVERSATIONS_PER_PATTERN = 4
_TOTAL_CONVERSATIONS = _CONVERSATIONS_PER_PATTERN * len(_PATTERN_CONFIGS)


async def _generate_all(
    chat_model, corpus, shared_terms
) -> list[GeneratedConversation]:
    """Run the full two-phase generation pipeline."""
    conversations: list[GeneratedConversation] = []
    conv_index = 0

    for pattern_config in _PATTERN_CONFIGS:
        pattern_name = pattern_config["name"]
        print(f"\n--- Pattern: {pattern_name} ---")

        for i in range(_CONVERSATIONS_PER_PATTERN):
            conv_index += 1
            conv_id = f"mt-{conv_index:03d}"
            print(f"  [{conv_id}] Planning arc...", end=" ", flush=True)

            # Phase A: Plan the arc
            plan = await _plan_conversation(
                chat_model, pattern_config, corpus, shared_terms, conv_index
            )
            if plan is None:
                print("FAILED (arc planning)")
                continue

            print(
                f"{plan.num_turns} turns planned. Generating turns...",
                end=" ",
                flush=True,
            )

            # Phase B: Generate turns
            generated_turns: list[GeneratedTurn] = []
            all_turns_ok = True
            conversation_goal = ""

            for turn_plan in plan.turns:
                turn = await _generate_turn(
                    chat_model, plan, turn_plan, corpus, generated_turns
                )
                if turn is None:
                    print(f"FAILED (turn {turn_plan.turn_number})")
                    all_turns_ok = False
                    break
                generated_turns.append(turn)
                if turn.conversation_goal:
                    conversation_goal = turn.conversation_goal

            if not all_turns_ok or not generated_turns:
                continue

            # Collect all reference topics
            all_topics = set()
            for t in generated_turns:
                all_topics.update(t.reference_topics)

            conv = GeneratedConversation(
                conversation_id=conv_id,
                pattern_type=pattern_name,
                primary_topic=plan.primary_topic,
                secondary_topic=plan.secondary_topic,
                conversation_goal=conversation_goal,
                reference_topics=sorted(all_topics),
                turns=generated_turns,
            )

            # Phase C: Validation
            warnings = _validate_conversation(conv, corpus)
            if warnings:
                for w in warnings:
                    logger.warning(w)

            conversations.append(conv)
            print(f"OK ({len(generated_turns)} turns)")

    return conversations


def main() -> None:
    import asyncio

    from rag_api.config import Settings
    from rag_api.services.ai import create_chat_model

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    settings = Settings()

    if not settings.AI_SERVICE_API_KEY or settings.AI_SERVICE_API_KEY == "test-key":
        print("ERROR: Real AI credentials required.")
        print("       Set AI_SERVICE_API_KEY (and related vars) in your .env file.")
        sys.exit(1)

    # Use the LangChain chat model factory (ainvoke-compatible) with the eval
    # deployment and custom temperature for diverse generation.
    chat_model = create_chat_model(
        settings.AI_SERVICE_CHAT_EVAL_DEPLOYMENT_NAME,
        temperature=0.7,
        max_retries=2,
        streaming=False,
    )

    print("Loading corpus from sample content modules...")
    corpus = _load_corpus()
    shared_terms = _load_shared_terms()
    print(f"  Loaded {len(corpus)} topics, {len(shared_terms)} shared terms")

    print(
        f"\nGenerating {_TOTAL_CONVERSATIONS} multi-turn conversations "
        f"({_CONVERSATIONS_PER_PATTERN} per pattern, {len(_PATTERN_CONFIGS)} patterns)..."
    )

    conversations = asyncio.run(_generate_all(chat_model, corpus, shared_terms))

    if not conversations:
        print("\nERROR: No conversations generated successfully.")
        sys.exit(1)

    # Compute stats
    total_turns = sum(len(c.turns) for c in conversations)
    patterns_count = {}
    for c in conversations:
        patterns_count[c.pattern_type] = patterns_count.get(c.pattern_type, 0) + 1

    output = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": settings.AI_SERVICE_CHAT_EVAL_DEPLOYMENT_NAME,
        "generator_version": "1.0",
        "conversations": [c.model_dump() for c in conversations],
    }

    out_path = REPO_ROOT / "tests" / "fixtures" / "eval_multiturn_dataset.json"
    out_path.write_text(
        json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(
        f"\nSaved {len(conversations)} conversations ({total_turns} turns) → {out_path}"
    )
    print("\nPattern breakdown:")
    for pattern, count in sorted(patterns_count.items()):
        print(f"  {pattern}: {count} conversations")

    # Report dropped-context stats (validation already ran in _generate_all)
    empty_turns = sum(
        1 for c in conversations for t in c.turns if not t.reference_contexts
    )
    if empty_turns:
        print(
            f"\n{empty_turns} turn(s) ended with empty reference_contexts after verbatim filtering."
        )

    print("\nNext steps:")
    print("  1. Review and curate the conversations")
    print("  2. Commit tests/fixtures/eval_multiturn_dataset.json")
    print("  3. Run: make run-eval")


if __name__ == "__main__":
    main()

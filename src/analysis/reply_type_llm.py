"""
LLM reply-type labeler (Groq, free tier) — the DEFAULT reply-type labeler
(see interaction_analysis.label_all_reply_types). Drop-in for the rule-based
`interaction_analysis.label_reply_type`, same signature:
`label_reply_type_llm(text) -> (labels, evidence)`.

Why this is the default: the rule-based labeler scored F1 0.57-0.60 on the
gold replies, with Clarification Question and Encouragement essentially
unreachable by keywords — those are semantic judgments. The rule-based
labeler (interaction_analysis.label_reply_type) is still in the codebase and
can be passed explicitly via `label_all_reply_types(posts_df,
labeler=label_reply_type)` if ever needed for comparison.

Design notes
  * Structured outputs (a boolean per label, requested via Groq's JSON mode)
    guarantee a valid multi-label result — no parsing of free text, every
    label explicitly decided.
  * The 5 labels and their definitions come from the paper (see src.config).
  * Cached per-reply by content hash (config.REPLY_TYPE_LLM_CACHE_PATH) since
    a corpus has hundreds/thousands of replies and `analyze` is re-run often
    during iteration — without this every run would re-call Groq for every
    reply.
  * label_reply_types_batch classifies cache-miss replies in parallel
    (config.GROQ_MAX_CONCURRENCY workers) — this is the path
    interaction_analysis.label_all_reply_types uses by default; one call at
    a time would make a 300-topic corpus (thousands of replies)
    impractically slow. label_reply_type_llm (single-item) stays
    serial/cache-aware for one-off use.

Auth: needs GROQ_API_KEY in the environment (free key at console.groq.com).
MODEL is config.REPLY_TYPE_LLM_MODEL; the label set and system prompt live in
src.config (REPLY_TYPE_LLM_FIELD_LABELS / REPLY_TYPE_LLM_SYSTEM_PROMPT) so a
label change is one edit there.
"""

from pydantic import BaseModel

from src import config
from src.utils.helpers import (
    call_groq_json,
    content_hash,
    load_json_cache,
    parallel_cached_map,
    save_json_cache,
)


class ReplyTypeLabels(BaseModel):
    """One boolean per label — multi-label, every label explicitly decided."""
    concrete_suggestion: bool
    explanation: bool
    clarification_question: bool
    encouragement_positive_reaction: bool
    off_topic_unclear: bool


def _labels_from_flags(flags):
    """Map a {field: bool} dict -> labels list (fallback if none set)."""
    labels = [config.REPLY_TYPE_LLM_FIELD_LABELS[f] for f, on in flags.items() if on]
    if not labels:
        labels = [config.REPLY_TYPE_FALLBACK]
    return labels


def _fetch_reply_type(text):
    """One Groq call, no caching (caching is the caller's job)."""
    result = call_groq_json(
        model=config.REPLY_TYPE_LLM_MODEL,
        system_prompt=config.REPLY_TYPE_LLM_SYSTEM_PROMPT,
        user_content=f"Reply:\n\n{text}",
        schema_model=ReplyTypeLabels,
        max_completion_tokens=1536,
        feature_description="Reply-type labeling",
    )
    return {field: getattr(result, field) for field in config.REPLY_TYPE_LLM_FIELD_LABELS}


def label_reply_type_llm(text):
    """Drop-in for rule-based label_reply_type (single-item, cache-aware).
    Returns (labels, evidence).
    """
    cache_path = config.REPLY_TYPE_LLM_CACHE_PATH
    cache = load_json_cache(cache_path)
    key = content_hash(text or "")

    if key not in cache:
        cache[key] = _fetch_reply_type(text)
        save_json_cache(cache_path, cache)

    flags = cache[key]
    return _labels_from_flags(flags), {"llm_flags": flags}


def label_reply_types_batch(texts):
    """Batch entry point: classifies many replies at once, running
    cache-miss replies in parallel. Returns a list of (labels, evidence)
    aligned to `texts`.
    """
    flags_list = parallel_cached_map(
        _fetch_reply_type, texts, key_fn=lambda t: t or "",
        cache_path=config.REPLY_TYPE_LLM_CACHE_PATH,
        max_workers=config.GROQ_MAX_CONCURRENCY,
    )
    return [(_labels_from_flags(flags), {"llm_flags": flags}) for flags in flags_list]


if __name__ == "__main__":
    # Re-label the validation sample's replies with Groq, keeping the gold
    # columns, then score against gold — the same comparison used for the rules.
    import json

    import pandas as pd

    from src.analysis.validation import compute_agreement

    CSV = "data/validation_sample.csv"
    df = pd.read_csv(CSV, dtype=str).fillna("")
    is_reply = df["is_initial_post"].str.lower().ne("true")
    print(f"Labeling {int(is_reply.sum())} replies with {config.REPLY_TYPE_LLM_MODEL} ...")
    for idx, row in df[is_reply].iterrows():
        labels, _ = label_reply_type_llm(row["post"])
        df.at[idx, "auto_reply_types"] = "; ".join(labels)
    df.to_csv(CSV, index=False)
    print(json.dumps(compute_agreement(CSV), indent=2))

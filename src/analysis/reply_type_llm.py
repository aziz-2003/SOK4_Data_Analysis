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
    concrete_suggestion: bool
    explanation: bool
    clarification_question: bool
    encouragement_positive_reaction: bool
    off_topic_unclear: bool


def _labels_from_flags(flags):
    labels = [config.REPLY_TYPE_LLM_FIELD_LABELS[f] for f, on in flags.items() if on]
    if not labels:
        labels = [config.REPLY_TYPE_FALLBACK]
    return labels


def _fetch_reply_type(text):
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
    cache_path = config.REPLY_TYPE_LLM_CACHE_PATH
    cache = load_json_cache(cache_path)
    key = content_hash(text or "")

    if key not in cache:
        cache[key] = _fetch_reply_type(text)
        save_json_cache(cache_path, cache)

    flags = cache[key]
    return _labels_from_flags(flags), {"llm_flags": flags}


def label_reply_types_batch(texts):
    flags_list = parallel_cached_map(
        _fetch_reply_type, texts, key_fn=lambda t: t or "",
        cache_path=config.REPLY_TYPE_LLM_CACHE_PATH,
        max_workers=config.GROQ_MAX_CONCURRENCY,
    )
    return [(_labels_from_flags(flags), {"llm_flags": flags}) for flags in flags_list]


if __name__ == "__main__":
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

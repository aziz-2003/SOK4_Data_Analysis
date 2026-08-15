"""
Step 1 of the pipeline: thread OUTCOME labeling (solved / unsolved / unknown).

Runs BEFORE reply-type / emotion analysis because it is the target variable for
the later correlation ("which reply types go with a higher solved rate?").

Classified by an LLM (Groq, config.OUTCOME_LLM_MODEL) reading the whole
thread — title, initial post, and every reply tagged by who wrote it — rather
than keyword matching, so implied resolutions aren't missed just because they
don't match a fixed phrase list. The methodology (OP-priority, last-signal-
wins, no evidence => unknown, NOT unsolved) lives in
config.OUTCOME_LLM_SYSTEM_PROMPT and is enforced by the model, not by code
here.

Needs GROQ_API_KEY in the environment. There is no rule-based fallback: if
the key is missing or the API is unreachable, this raises rather than
silently mislabeling.

label_all_outcomes runs cache-miss threads in parallel
(config.GROQ_MAX_CONCURRENCY workers, see helpers.parallel_cached_map) —
one call at a time would make a 300-topic corpus impractically slow.
label_thread_outcome (single-thread) stays serial/cache-aware for one-off
use, e.g. debugging a single thread.
"""

from typing import Literal

import pandas as pd
from pydantic import BaseModel

from src import config
from src.utils.helpers import (
    build_thread_transcript,
    call_groq_json,
    content_hash,
    load_json_cache,
    parallel_cached_map,
    save_json_cache,
)


class OutcomeLabel(BaseModel):
    outcome: Literal["solved", "unsolved", "unknown"]
    evidence: str


def _fetch_outcome(transcript):
    """One Groq call, no caching (caching is the caller's job — see
    _classify_thread_llm for single-item use, label_all_outcomes for the
    parallel batch path)."""
    result = call_groq_json(
        model=config.OUTCOME_LLM_MODEL,
        system_prompt=config.OUTCOME_LLM_SYSTEM_PROMPT,
        user_content=transcript,
        schema_model=OutcomeLabel,
        max_completion_tokens=2048,
        feature_description="Outcome labeling",
    )
    return {"outcome": result.outcome, "evidence": result.evidence}


def _classify_thread_llm(transcript):
    """Call Groq once for this thread's transcript (single-item, cache-aware).
    Returns (outcome, evidence).
    """
    cache_path = config.OUTCOME_LLM_CACHE_PATH
    cache = load_json_cache(cache_path)
    key = content_hash(transcript)

    if key not in cache:
        cache[key] = _fetch_outcome(transcript)
        save_json_cache(cache_path, cache)

    entry = cache[key]
    return entry["outcome"], entry["evidence"]


def label_thread_outcome(thread_posts):
    """Label one thread. `thread_posts` is a per-thread frame (already tidy).

    Returns dict: outcome, outcome_reason.
    """
    transcript = build_thread_transcript(thread_posts)
    outcome, evidence = _classify_thread_llm(transcript)
    return {"outcome": outcome, "outcome_reason": evidence}


def label_all_outcomes(posts_df):
    """Return a per-thread frame: topic_id, title, poster, outcome,
    outcome_reason, n_posts, n_replies.

    Cache-miss threads are classified in parallel — see module docstring.
    """
    groups = list(posts_df.groupby("topic_id"))
    transcripts = [build_thread_transcript(group) for _, group in groups]

    results = parallel_cached_map(
        _fetch_outcome, transcripts, key_fn=lambda t: t,
        cache_path=config.OUTCOME_LLM_CACHE_PATH,
        max_workers=config.GROQ_MAX_CONCURRENCY,
    )

    rows = []
    for (topic_id, group), res in zip(groups, results):
        first = group.iloc[0]
        rows.append({
            "topic_id": topic_id,
            "title": first.get("title"),
            "poster": first.get("poster"),
            "outcome": res["outcome"],
            "outcome_reason": res["evidence"],
            "n_posts": len(group),
            "n_replies": int((~group["is_initial_post"]).sum()),
        })
    return pd.DataFrame(rows).sort_values("topic_id").reset_index(drop=True)


if __name__ == "__main__":
    from src.preprocessing.clean_posts import load_structured_posts

    posts = load_structured_posts("data/sample_topics.csv", "data/sample_each_topic.csv")
    outcomes = label_all_outcomes(posts)
    print(outcomes.to_string())
    print("\noutcome counts:\n", outcomes["outcome"].value_counts())

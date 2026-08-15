"""
Step 3 of the pipeline: EMOTION labeling (RQ3), thread-level, LLM-classified.

Runs AFTER outcome labeling (Step 1) because "Happiness" needs to know
whether — and how quickly — the thread was solved (see below). Classified by
an LLM (Groq, config.EMOTION_LLM_MODEL) reading the whole thread once, the
same transcript shape used for outcome labeling
(src.utils.helpers.build_thread_transcript), rather than per-post keyword
matching. This makes emotion a THREAD-level annotation like outcome and
problem cluster, not a per-post signal aggregated afterward — which is what
lets "which problems cause the most frustration/confusion/happiness" be
answered directly by grouping threads on cluster_id.

Labels (multi-label, see src.config.EMOTION_LABELS):
  Frustration   the OP (mainly) expresses frustration somewhere in the thread
  Confusion     the OP expresses not understanding, beyond the original ask
  Happiness     the problem was solved, solved QUICKLY (within
                config.HAPPINESS_QUICK_MAX_REPLIES replies), and the OP
                expressed genuine positive feeling about it

Happiness is a hybrid judgment: the LLM reads the text for a genuine positive
reaction (`happy_reaction`), but the "solved" and "quickly" parts are
deterministic facts already computed elsewhere (outcome_labeling.py's
outcome, and the reply count) and are ANDed in here in code — not left to the
model to reason about numeric thresholds itself.

Needs GROQ_API_KEY in the environment, same as outcome_labeling.py. No
rule-based fallback.

label_all_emotions runs cache-miss threads in parallel
(config.GROQ_MAX_CONCURRENCY workers, see helpers.parallel_cached_map) —
one call at a time would make a 300-topic corpus impractically slow.
label_thread_emotions (single-thread) stays serial/cache-aware for one-off
use.
"""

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


class ThreadEmotions(BaseModel):
    frustration: bool
    confusion: bool
    happy_reaction: bool
    evidence: str


def _fetch_emotions(transcript):
    """One Groq call, no caching. Returns the raw text signal
    (happy_reaction, not yet gated by outcome/speed)."""
    result = call_groq_json(
        model=config.EMOTION_LLM_MODEL,
        system_prompt=config.EMOTION_LLM_SYSTEM_PROMPT,
        user_content=transcript,
        schema_model=ThreadEmotions,
        max_completion_tokens=2048,
        feature_description="Emotion labeling",
    )
    return {
        "frustration": result.frustration,
        "confusion": result.confusion,
        "happy_reaction": result.happy_reaction,
        "evidence": result.evidence,
    }


def _classify_thread_llm(transcript):
    """Call Groq once for this thread's transcript (single-item, cache-aware)."""
    cache_path = config.EMOTION_LLM_CACHE_PATH
    cache = load_json_cache(cache_path)
    key = content_hash(transcript)

    if key not in cache:
        cache[key] = _fetch_emotions(transcript)
        save_json_cache(cache_path, cache)

    return cache[key]


def _gate_happiness(raw, outcome, n_replies):
    return (
        raw["happy_reaction"]
        and outcome == "solved"
        and n_replies <= config.HAPPINESS_QUICK_MAX_REPLIES
    )


def label_thread_emotions(thread_posts, outcome, n_replies):
    """Label one thread's emotions. Returns dict: frustration, confusion,
    happiness, emotion_evidence.

    `outcome`/`n_replies` come from outcome_labeling.py's per-thread output —
    Happiness = happy_reaction (text) AND outcome == "solved" AND
    n_replies <= config.HAPPINESS_QUICK_MAX_REPLIES (facts, gated in code).
    """
    transcript = build_thread_transcript(thread_posts)
    result = _classify_thread_llm(transcript)
    return {
        "frustration": result["frustration"],
        "confusion": result["confusion"],
        "happiness": _gate_happiness(result, outcome, n_replies),
        "emotion_evidence": result["evidence"],
    }


def label_all_emotions(posts_df, thread_outcomes):
    """Return a per-thread frame: topic_id, frustration, confusion,
    happiness, emotion_evidence.

    `thread_outcomes` is outcome_labeling.label_all_outcomes' output — needed
    up front because Happiness depends on it. Cache-miss threads are
    classified in parallel — see module docstring.
    """
    outcome_map = thread_outcomes.set_index("topic_id")["outcome"].to_dict()
    groups = list(posts_df.groupby("topic_id"))
    transcripts = [build_thread_transcript(group) for _, group in groups]

    raw_results = parallel_cached_map(
        _fetch_emotions, transcripts, key_fn=lambda t: t,
        cache_path=config.EMOTION_LLM_CACHE_PATH,
        max_workers=config.GROQ_MAX_CONCURRENCY,
    )

    rows = []
    for (topic_id, group), raw in zip(groups, raw_results):
        n_replies = int((~group["is_initial_post"]).sum())
        outcome = outcome_map.get(topic_id, "unknown")
        rows.append({
            "topic_id": topic_id,
            "frustration": raw["frustration"],
            "confusion": raw["confusion"],
            "happiness": _gate_happiness(raw, outcome, n_replies),
            "emotion_evidence": raw["evidence"],
        })
    return pd.DataFrame(rows).sort_values("topic_id").reset_index(drop=True)


if __name__ == "__main__":
    from src.analysis.outcome_labeling import label_all_outcomes
    from src.preprocessing.clean_posts import load_structured_posts

    posts = load_structured_posts("data/sample_topics.csv", "data/sample_each_topic.csv")
    outcomes = label_all_outcomes(posts)
    emotions = label_all_emotions(posts, outcomes)
    print(emotions.to_string())
    print("\nfrustration threads:", int(emotions["frustration"].sum()))
    print("confusion threads:", int(emotions["confusion"].sum()))
    print("happiness threads:", int(emotions["happiness"].sum()))

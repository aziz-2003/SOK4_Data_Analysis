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
    transcript = build_thread_transcript(thread_posts)
    result = _classify_thread_llm(transcript)
    return {
        "frustration": result["frustration"],
        "confusion": result["confusion"],
        "happiness": _gate_happiness(result, outcome, n_replies),
        "emotion_evidence": result["evidence"],
    }


def label_all_emotions(posts_df, thread_outcomes):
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

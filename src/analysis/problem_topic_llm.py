from typing import Literal, Optional

import pandas as pd
from pydantic import BaseModel

from src import config
from src.analysis.commun_problems import PROBLEM_TOPIC_LABELS
from src.utils.helpers import (
    call_groq_json,
    content_hash,
    load_json_cache,
    parallel_cached_map,
    save_json_cache,
)

FLAG_FIELDS = tuple(config.PROBLEM_TOPIC_LLM_FIELD_LABELS)


class ProblemTopicLabels(BaseModel):
    motion: bool
    looks: bool
    sound: bool
    events: bool
    control: bool
    sensing: bool
    operators: bool
    variables: bool
    my_blocks: bool
    clones: bool
    saving_progress: bool
    project_runs_slow: bool
    scratch_website_problems: bool
    other_unclear: bool
    primary_topic: Optional[Literal[
        "motion", "looks", "sound", "events", "control", "sensing",
        "operators", "variables", "my_blocks", "clones", "saving_progress",
        "project_runs_slow", "scratch_website_problems", "other_unclear",
    ]] = None


def problem_topic_text(title, post):
    parts = [p for p in (title, post) if p and p == p]
    title_text = str(parts[0]) if parts else ""
    post_text = str(parts[1]) if len(parts) > 1 else ""
    return f"Thread title: {title_text}\n\nOriginal post:\n{post_text}"


def _fetch_problem_topics(text):
    result = call_groq_json(
        model=config.PROBLEM_TOPIC_LLM_MODEL,
        system_prompt=config.PROBLEM_TOPIC_LLM_SYSTEM_PROMPT,
        user_content=text,
        schema_model=ProblemTopicLabels,
        max_completion_tokens=256,
        feature_description="Problem-topic labeling",
    )
    payload = {field: getattr(result, field) for field in FLAG_FIELDS}
    payload["primary_topic"] = result.primary_topic
    return payload


def _labels_from_flags(flags):
    labels = [
        config.PROBLEM_TOPIC_LLM_FIELD_LABELS[field]
        for field in FLAG_FIELDS
        if flags.get(field)
    ]
    specific = [l for l in labels if l != config.PROBLEM_TOPIC_FALLBACK]
    return specific or [config.PROBLEM_TOPIC_FALLBACK]


def _primary_label(flags, labels):
    primary = config.PROBLEM_TOPIC_LLM_FIELD_LABELS.get(flags.get("primary_topic"))
    if primary in labels:
        return primary
    return labels[0]


def label_problem_topics_llm(title, post):
    cache_path = config.PROBLEM_TOPIC_LLM_CACHE_PATH
    cache = load_json_cache(cache_path)
    text = problem_topic_text(title, post)
    key = content_hash(text)

    if key not in cache:
        cache[key] = _fetch_problem_topics(text)
        save_json_cache(cache_path, cache)

    flags = cache[key]
    labels = _labels_from_flags(flags)
    return labels, _primary_label(flags, labels)


def label_all_problem_topics(posts_df):
    initials = (
        posts_df[posts_df["is_initial_post"]]
        .sort_values("topic_id")
        .reset_index(drop=True)
    )
    texts = [
        problem_topic_text(row.get("title"), row.get("post"))
        for _, row in initials.iterrows()
    ]

    results = parallel_cached_map(
        _fetch_problem_topics, texts, key_fn=lambda t: t,
        cache_path=config.PROBLEM_TOPIC_LLM_CACHE_PATH,
        max_workers=config.GROQ_MAX_CONCURRENCY,
    )

    rows = []
    for (_, row), flags in zip(initials.iterrows(), results):
        labels = _labels_from_flags(flags)
        primary = _primary_label(flags, labels)
        rows.append({
            "topic_id": row["topic_id"],
            "title": row.get("title"),
            "problem_topics": labels,
            "primary_problem_topic": primary,
            "problem_topic_id": PROBLEM_TOPIC_LABELS.index(primary),
            "n_topics": len(labels),
        })
    return pd.DataFrame(rows).sort_values("topic_id").reset_index(drop=True)


if __name__ == "__main__":
    from src.preprocessing.clean_posts import load_structured_posts

    posts = load_structured_posts("data/topics.csv", "data/each_topic.csv")
    topics = label_all_problem_topics(posts)
    topics.to_csv("data/problem_topics.csv", index=False)

    n = len(topics)
    print(f"\nthreads: {n}")
    print(f"mean topics per thread: {round(topics['n_topics'].mean(), 2)}")

    print("\n=== common problems (each thread counted once) ===")
    for label, count in topics["primary_problem_topic"].value_counts().items():
        print(f"  {label:<30} {count:>4}  ({count / n:.1%})")

    print("\n=== topic prevalence (threads may count in several) ===")
    exploded = topics.explode("problem_topics")["problem_topics"].value_counts()
    for label, count in exploded.items():
        print(f"  {label:<30} {count:>4}  ({count / n:.1%})")

    print("\nwrote data/problem_topics.csv")

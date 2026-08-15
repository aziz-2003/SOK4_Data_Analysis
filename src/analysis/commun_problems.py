from collections import Counter

import pandas as pd

from src import config
from src.utils.helpers import matched_keywords, normalize_text, tokenize_words

PROBLEM_TOPIC_LABELS = list(config.PROBLEM_TOPIC_RULES.keys()) + [
    config.PROBLEM_TOPIC_FALLBACK
]
REQUEST_TYPE_LABELS = list(config.REQUEST_TYPE_RULES.keys())


def problem_text(title, post):
    parts = [title, post]
    return normalize_text(" ".join(str(p) for p in parts if p and p == p))


def label_problem(title, post):
    norm = problem_text(title, post)

    topics = {}
    for label, keywords in config.PROBLEM_TOPIC_RULES.items():
        hits = matched_keywords(norm, keywords)
        if hits:
            topics[label] = hits

    requests_ = {}
    for label, keywords in config.REQUEST_TYPE_RULES.items():
        hits = matched_keywords(norm, keywords)
        if hits:
            requests_[label] = hits

    topic_labels = list(topics.keys()) or [config.PROBLEM_TOPIC_FALLBACK]
    request_labels = list(requests_.keys()) or [config.REQUEST_TYPE_FALLBACK]

    evidence = {**topics, **requests_}
    return topic_labels, request_labels, evidence


def label_all_problems(posts_df):
    initials = posts_df[posts_df["is_initial_post"]]
    rows = []
    for _, row in initials.iterrows():
        topics, requests_, evidence = label_problem(row.get("title"), row.get("post"))
        rows.append({
            "topic_id": row["topic_id"],
            "title": row.get("title"),
            "problem_topics": topics,
            "request_types": requests_,
            "problem_evidence": evidence,
            "n_topics": len(topics),
        })
    return pd.DataFrame(rows).sort_values("topic_id").reset_index(drop=True)


def frequent_terms(posts_df, top_n=40, initial_only=True):
    frame = posts_df[posts_df["is_initial_post"]] if initial_only else posts_df
    counter = Counter()
    for _, row in frame.iterrows():
        text = problem_text(row.get("title"), row.get("post")) if initial_only \
            else normalize_text(row.get("post"))
        counter.update(tokenize_words(
            text,
            min_len=config.FREQUENT_TERM_MIN_LEN,
            stopwords=frozenset(config.FREQUENT_TERM_STOPWORDS),
        ))
    return (
        pd.Series(dict(counter.most_common(top_n)), dtype="int64")
        .rename("count")
        .rename_axis("term")
    )


def scratch_term_counts(posts_df, initial_only=True):
    frame = posts_df[posts_df["is_initial_post"]] if initial_only else posts_df
    terms = config.SCRATCH_TERMS
    thread_hits = Counter()
    total = 0
    for _, row in frame.iterrows():
        total += 1
        text = problem_text(row.get("title"), row.get("post")) if initial_only \
            else normalize_text(row.get("post"))
        for term in set(matched_keywords(text, terms)):
            thread_hits[term] += 1

    out = pd.DataFrame(
        [{"term": t, "n_threads": thread_hits.get(t, 0)} for t in terms]
    ).set_index("term")
    out["share_of_threads"] = (out["n_threads"] / total).round(3) if total else 0.0
    return out.sort_values("n_threads", ascending=False)


if __name__ == "__main__":
    from src.preprocessing.clean_posts import load_structured_posts

    posts = load_structured_posts("data/sample_topics.csv", "data/sample_each_topic.csv")
    problems = label_all_problems(posts)
    print("threads:", len(problems))
    print("\ntopic counts:\n",
          problems.explode("problem_topics")["problem_topics"].value_counts())
    print("\nrequest-type counts:\n",
          problems.explode("request_types")["request_types"].value_counts())
    print("\nfrequent terms:\n", frequent_terms(posts, top_n=20))

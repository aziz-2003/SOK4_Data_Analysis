"""
RQ1: what programming-related problem types appear most often, and how do they
differ in number of replies and solved rate?

Runs BEFORE the reply-level labelers in the pipeline order the paper gives
("Structured dataset -> Common Problems/Topics exploration -> Emotion and
support detection -> Outcome analysis"), and works on a different unit than the
rest of the analysis: a problem belongs to a THREAD, and it is stated in the
title + initial post. Replies are ignored here — they describe the answer, not
the question.

Two label families, both multi-label (see src.config):

  problem_topics   what the problem is about, in Scratch's own words. Nine of
                   the categories are the block-palette names children read in
                   the editor every day — Motion, Looks, Sound, Events,
                   Control, Sensing, Operators, Variables, My Blocks — plus
                   four the corpus needs but the palette has no name for:
                   Clones, Saving progress, Project runs slow, Scratch website
                   problems (fallback: Other / Unclear)

  request_types    the paper's example groups: Debugging Problem,
                   Question About Blocks, Project Feedback, General Help
                   Request (also the fallback)

Naming these after the block palette rather than after software-engineering
concepts is deliberate: the paper's motivation is to see children's
difficulties "from data instead of only assuming them from an adult or teacher
perspective", and a taxonomy of "control flow" and "API questions" would put
that adult perspective straight back in.

Plus the descriptive overview the paper asks for first — frequent words and
Scratch-specific term counts over the initial posts.

Keyword matching is word-boundary based (helpers.matched_keywords), unlike the
substring matching used by the reply-type / outcome labelers; see the note in
src.config.
"""

from collections import Counter

import pandas as pd

from src import config
from src.utils.helpers import normalize_text, matched_keywords, tokenize_words

PROBLEM_TOPIC_LABELS = list(config.PROBLEM_TOPIC_RULES.keys()) + [
    config.PROBLEM_TOPIC_FALLBACK
]
REQUEST_TYPE_LABELS = list(config.REQUEST_TYPE_RULES.keys())


def problem_text(title, post):
    """The text a thread's problem is stated in: title + initial post.

    The title carries a lot of signal in this corpus ("Individual Clone IDs",
    "really bad lag") and is often more on-topic than the post body, so it is
    concatenated rather than dropped.
    """
    parts = [title, post]
    return normalize_text(" ".join(str(p) for p in parts if p and p == p))


def label_problem(title, post):
    """Return (topics, request_types, evidence) for one thread.

    evidence maps label -> matched keywords, for the manual spot-check.
    """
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
    """One row per thread: topic_id, title, problem_topics, request_types,
    problem_evidence, n_topics.

    Reads only the initial post of each thread.
    """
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


# ---------------------------------------------------------------------------
# Descriptive overview: frequent words + Scratch-specific terms
# ---------------------------------------------------------------------------

def frequent_terms(posts_df, top_n=40, initial_only=True):
    """Most frequent content words across the corpus.

    initial_only=True (default) counts the questions children ask; pass False
    to include replies. Stopwords and the min token length come from config.
    """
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
    """How often each Scratch-specific term appears, and in how many threads.

    Counted with word-boundary matching, so "list" does not pick up "listen".
    Returns a frame indexed by term with columns n_threads / share_of_threads,
    sorted by thread coverage.
    """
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

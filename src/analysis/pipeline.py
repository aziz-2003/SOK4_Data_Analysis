"""
Orchestrator: run the full labeling pipeline and build the thread-level feature
table used for the correlation analysis.

Flow:
  raw CSVs --clean_posts--> tidy post frame
           --commun_problems--> per-thread problem topics (RQ1)
           --outcome_labeling--> per-thread solved/unsolved/unclear   (Step 1)
           --interaction_analysis--> reply_types per reply            (Step 2)
           --emotion_detection--> is_frustration per post             (Step 3)

Outputs (written under data/ by run_and_save):
  labeled_posts.csv     one row per post, with reply_types + is_frustration
  thread_features.csv   one row per thread: outcome, n_replies, problem topics
                        + request types, per-reply-type counts/flags,
                        frustration counts/flags
"""

import ast

import pandas as pd

from src import config
from src.preprocessing.clean_posts import load_structured_posts
from src.analysis.outcome_labeling import label_all_outcomes
from src.analysis.interaction_analysis import label_all_reply_types
from src.analysis.emotion_detection import label_all_emotions
from src.analysis.commun_problems import (
    label_all_problems, PROBLEM_TOPIC_LABELS, REQUEST_TYPE_LABELS,
)

REPLY_TYPE_LABELS = list(config.REPLY_TYPE_RULES.keys()) + [config.REPLY_TYPE_FALLBACK]
EMOTION_LABELS = config.EMOTION_LABELS + [config.EMOTION_FALLBACK]


def label_posts(topics_path="data/topics.csv", posts_path="data/each_topic.csv",
                reply_labeler=None):
    """Return the fully-labeled post frame (reply_types + is_frustration).

    reply_labeler: optional text -> (labels, evidence) callable for reply-type
    (defaults to the rule-based labeler; pass the LLM labeler for the Claude
    pass). Outcome and frustration are always rule-based.
    """
    posts = load_structured_posts(topics_path, posts_path)
    posts = label_all_reply_types(posts, labeler=reply_labeler)
    posts = label_all_emotions(posts)
    return posts


def build_thread_features(posts_labeled, thread_outcomes, problems=None):
    """One row per thread: outcome + problem topics + reply-type counts/flags
    + frustration.

    `problems` is the RQ1 frame from commun_problems.label_all_problems;
    computed here if not supplied.
    """
    replies = posts_labeled[~posts_labeled["is_initial_post"]]
    exploded = replies.explode("reply_types")

    # reply-type counts per thread -> wide
    counts = (
        exploded.groupby(["topic_id", "reply_types"]).size()
        .unstack(fill_value=0)
        .reindex(columns=REPLY_TYPE_LABELS, fill_value=0)
    )
    counts.columns = [f"n_{c}" for c in counts.columns]

    # emotion counts per thread — the paper's RQ3 aggregation ("a thread may
    # contain two confusion signals, one frustration signal, and one gratitude
    # signal"). Counted over ALL posts, initial post included.
    emo = (
        posts_labeled.explode("emotions")
        .groupby(["topic_id", "emotions"]).size()
        .unstack(fill_value=0)
        .reindex(columns=EMOTION_LABELS, fill_value=0)
    )
    emo.columns = [f"n_{c}" for c in emo.columns]

    # frustration per thread (any post, and reply-only)
    frust = posts_labeled.groupby("topic_id")["is_frustration"].agg(
        n_frustration_posts="sum"
    )
    frust_replies = replies.groupby("topic_id")["is_frustration"].sum().rename(
        "n_frustration_replies"
    )

    feats = thread_outcomes.set_index("topic_id").join(
        [counts, emo, frust, frust_replies]
    )
    feats = feats.fillna(0)

    # boolean "thread contains at least one reply of type X"
    for label in REPLY_TYPE_LABELS:
        feats[f"has_{label}"] = feats[f"n_{label}"] > 0
    for label in EMOTION_LABELS:
        feats[f"has_{label}"] = feats[f"n_{label}"] > 0
    feats["has_frustration"] = feats["n_frustration_posts"] > 0

    feats = feats.reset_index()

    # RQ1 problem topics: multi-label per thread -> one boolean column each
    if problems is None:
        problems = label_all_problems(posts_labeled)
    feats = feats.merge(
        problems[["topic_id", "problem_topics", "request_types"]],
        on="topic_id", how="left",
    )
    feats["problem_topics"] = feats["problem_topics"].apply(
        lambda v: v if isinstance(v, list) else []
    )
    feats["request_types"] = feats["request_types"].apply(
        lambda v: v if isinstance(v, list) else []
    )
    for label in PROBLEM_TOPIC_LABELS:
        feats[f"topic_{label}"] = feats["problem_topics"].apply(lambda v: label in v)
    for label in REQUEST_TYPE_LABELS:
        feats[f"request_{label}"] = feats["request_types"].apply(lambda v: label in v)

    return feats


def run(topics_path="data/topics.csv", posts_path="data/each_topic.csv",
        reply_labeler=None):
    """Run everything in-memory. Returns (posts_labeled, thread_features)."""
    posts_labeled = label_posts(topics_path, posts_path, reply_labeler=reply_labeler)
    outcomes = label_all_outcomes(posts_labeled)
    thread_features = build_thread_features(posts_labeled, outcomes)
    return posts_labeled, thread_features


def run_and_save(
    topics_path="data/topics.csv",
    posts_path="data/each_topic.csv",
    out_dir="data",
    reply_labeler=None,
):
    posts_labeled, thread_features = run(topics_path, posts_path,
                                         reply_labeler=reply_labeler)

    posts_out = posts_labeled.copy()
    # serialize list/dict columns as strings for CSV round-tripping
    posts_out["reply_types"] = posts_out["reply_types"].apply(list)
    posts_out["reply_type_evidence"] = posts_out["reply_type_evidence"].astype(str)
    posts_out["emotions"] = posts_out["emotions"].apply(list)
    posts_out.to_csv(f"{out_dir}/labeled_posts.csv", index=False)

    threads_out = thread_features.copy()
    for col in ("problem_topics", "request_types"):
        threads_out[col] = threads_out[col].apply(lambda v: "; ".join(v))
    threads_out.to_csv(f"{out_dir}/thread_features.csv", index=False)

    return posts_labeled, thread_features


def load_labeled_posts(path="data/labeled_posts.csv"):
    """Reload labeled_posts.csv, restoring the reply_types list column."""
    df = pd.read_csv(path)
    df["reply_types"] = df["reply_types"].apply(
        lambda s: ast.literal_eval(s) if isinstance(s, str) and s.startswith("[") else []
    )
    return df


if __name__ == "__main__":
    posts_labeled, thread_features = run_and_save(
        "data/sample_topics.csv", "data/sample_each_topic.csv"
    )
    print("threads:", len(thread_features), "| posts:", len(posts_labeled))
    print(thread_features[["topic_id", "outcome", "n_replies",
                           "n_Concrete Suggestion", "n_Explanation",
                           "has_frustration"]].to_string())

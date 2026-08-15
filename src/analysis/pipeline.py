"""
Orchestrator: run the full labeling pipeline and build the thread-level feature
table used for the correlation analysis.

Flow:
  raw CSVs --clean_posts--> tidy post frame
           --interaction_analysis--> reply_types per reply             (Step 2)
           --outcome_labeling--> per-thread solved/unsolved (binary)   (Step 1*)
           --emotion_detection--> per-thread Frustration/Confusion/
                                  Happiness                            (Step 3)
           --commun_problems--> per-thread problem topics (RQ1)
           --problem_clustering--> per-thread semantic cluster

  * Outcome now runs before emotion (not just conceptually "Step 1" but
    actually first in run()) because Happiness needs to know the thread's
    outcome and reply count.

Outputs (written under data/ by run_and_save):
  labeled_posts.csv     one row per post, with reply_types
  thread_features.csv   one row per thread: outcome, n_replies, problem topics
                        + request types + problem cluster, per-reply-type
                        counts/flags, emotion flags (Frustration/Confusion/
                        Happiness)
"""

import ast

import pandas as pd

from src import config
from src.analysis.commun_problems import (
    PROBLEM_TOPIC_LABELS,
    REQUEST_TYPE_LABELS,
    label_all_problems,
)
from src.analysis.emotion_detection import label_all_emotions
from src.analysis.interaction_analysis import label_all_reply_types
from src.analysis.outcome_labeling import label_all_outcomes
from src.analysis.problem_clustering import cluster_all_problems
from src.preprocessing.clean_posts import load_structured_posts

REPLY_TYPE_LABELS = config.REPLY_TYPE_LABELS
EMOTION_LABELS = config.EMOTION_LABELS


def label_posts(topics_path="data/topics.csv", posts_path="data/each_topic.csv",
                reply_labeler=None):
    """Return the reply-type-labeled post frame.

    reply_labeler: optional text -> (labels, evidence) callable for reply-type
    (defaults to the LLM labeler; pass interaction_analysis.label_reply_type
    for the rule-based path). Emotion is computed separately in run(), since
    it needs outcome + reply-count context Happiness depends on.
    """
    posts = load_structured_posts(topics_path, posts_path)
    posts = label_all_reply_types(posts, labeler=reply_labeler)
    return posts


def build_thread_features(posts_labeled, thread_outcomes, problems=None, clusters=None,
                          emotions=None):
    """One row per thread: outcome + problem topics + problem cluster +
    reply-type counts/flags + emotion flags.

    `problems` is the RQ1 frame from commun_problems.label_all_problems
    (keyword-based "Scratch concept" topics); `clusters` is the semantic
    clustering frame from problem_clustering.cluster_all_problems (the
    actual "common problem" per project documentation); `emotions` is the per-thread
    Frustration/Confusion/Happiness frame from emotion_detection.
    label_all_emotions. All computed here if not supplied.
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

    feats = thread_outcomes.set_index("topic_id").join([counts])
    feats = feats.fillna(0)

    # boolean "thread contains at least one reply of type X"
    for label in REPLY_TYPE_LABELS:
        feats[f"has_{label}"] = feats[f"n_{label}"] > 0

    feats = feats.reset_index()

    # RQ3: emotion, one LLM judgment per thread (not counted from posts, see
    # emotion_detection.py) -> has_Frustration / has_Confusion / has_Happiness
    if emotions is None:
        emotions = label_all_emotions(posts_labeled, thread_outcomes)
    emo_cols = {label.lower(): f"has_{label}" for label in EMOTION_LABELS}
    feats = feats.merge(
        emotions[["topic_id", *emo_cols.keys(), "emotion_evidence"]].rename(columns=emo_cols),
        on="topic_id", how="left",
    )
    for label in EMOTION_LABELS:
        feats[f"has_{label}"] = feats[f"has_{label}"].fillna(False).astype(bool)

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

    # RQ1 (Priority 1): semantic problem clusters, kept alongside (not instead
    # of) the keyword topic_* columns above.
    if clusters is None:
        clusters = cluster_all_problems(posts_labeled)
    feats = feats.merge(
        clusters[["topic_id", "cluster_id", "problem_label"]],
        on="topic_id", how="left",
    )
    feats["cluster_id"] = feats["cluster_id"].fillna(-1).astype(int)
    feats["problem_label"] = feats["problem_label"].fillna(
        config.PROBLEM_CLUSTER_INSUFFICIENT_DATA_LABEL
    )

    return feats


def run(topics_path="data/topics.csv", posts_path="data/each_topic.csv",
        reply_labeler=None):
    """Run everything in-memory. Returns (posts_labeled, thread_features).

    Outcome runs before emotion: Happiness needs to know the thread's
    outcome and reply count (see emotion_detection.py).
    """
    posts_labeled = label_posts(topics_path, posts_path, reply_labeler=reply_labeler)
    outcomes = label_all_outcomes(posts_labeled)
    emotions = label_all_emotions(posts_labeled, outcomes)
    thread_features = build_thread_features(posts_labeled, outcomes, emotions=emotions)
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
                           "has_Frustration"]].to_string())

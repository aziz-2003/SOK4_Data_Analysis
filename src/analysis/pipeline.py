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
from src.analysis.problem_topic_llm import label_all_problem_topics
from src.preprocessing.clean_posts import load_structured_posts

REPLY_TYPE_LABELS = config.REPLY_TYPE_LABELS
EMOTION_LABELS = config.EMOTION_LABELS


def label_posts(topics_path="data/topics.csv", posts_path="data/each_topic.csv",
                reply_labeler=None):
    posts = load_structured_posts(topics_path, posts_path)
    posts = label_all_reply_types(posts, labeler=reply_labeler)
    return posts


def build_thread_features(posts_labeled, thread_outcomes, problems=None,
                          problem_topics=None, emotions=None):
    replies = posts_labeled[~posts_labeled["is_initial_post"]]
    exploded = replies.explode("reply_types")

    counts = (
        exploded.groupby(["topic_id", "reply_types"]).size()
        .unstack(fill_value=0)
        .reindex(columns=REPLY_TYPE_LABELS, fill_value=0)
    )
    counts.columns = [f"n_{c}" for c in counts.columns]

    feats = thread_outcomes.set_index("topic_id").join([counts])
    feats = feats.fillna(0)

    for label in REPLY_TYPE_LABELS:
        feats[f"has_{label}"] = feats[f"n_{label}"] > 0

    feats = feats.reset_index()

    if emotions is None:
        emotions = label_all_emotions(posts_labeled, thread_outcomes)
    emo_cols = {label.lower(): f"has_{label}" for label in EMOTION_LABELS}
    feats = feats.merge(
        emotions[["topic_id", *emo_cols.keys(), "emotion_evidence"]].rename(columns=emo_cols),
        on="topic_id", how="left",
    )
    for label in EMOTION_LABELS:
        feats[f"has_{label}"] = feats[f"has_{label}"].fillna(False).astype(bool)

    if problems is None:
        problems = label_all_problems(posts_labeled)
    if problem_topics is None:
        problem_topics = label_all_problem_topics(posts_labeled)

    feats = feats.merge(
        problems[["topic_id", "request_types"]],
        on="topic_id", how="left",
    )
    feats = feats.merge(
        problem_topics[["topic_id", "problem_topics", "primary_problem_topic",
                        "problem_topic_id"]],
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

    feats["cluster_id"] = feats["problem_topic_id"].fillna(-1).astype(int)
    feats["problem_label"] = feats["primary_problem_topic"].fillna(
        config.PROBLEM_TOPIC_FALLBACK
    )

    return feats


def run(topics_path="data/topics.csv", posts_path="data/each_topic.csv",
        reply_labeler=None):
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
    posts_out["reply_types"] = posts_out["reply_types"].apply(list)
    posts_out["reply_type_evidence"] = posts_out["reply_type_evidence"].astype(str)
    posts_out.to_csv(f"{out_dir}/labeled_posts.csv", index=False)

    threads_out = thread_features.copy()
    for col in ("problem_topics", "request_types"):
        threads_out[col] = threads_out[col].apply(lambda v: "; ".join(v))
    threads_out.to_csv(f"{out_dir}/thread_features.csv", index=False)

    return posts_labeled, thread_features


def load_labeled_posts(path="data/labeled_posts.csv"):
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

"""
Step 4: correlation analysis between labels and thread outcome.

All analyses use the 3-way outcome (solved / unsolved / unknown — see
config.OUTCOME_LABELS, classified by outcome_labeling.py's LLM pass).
Operates on the thread-level feature table from pipeline.build_thread_features.

Provides:
  problem_topic_summary          RQ1: per problem topic, how many threads,
                                 their solved rate and their reply volume
  request_type_summary           RQ1: same, for the paper's request-type
                                 groups
  problem_cluster_summary        per semantic problem cluster: solved/
                                 unsolved/unknown counts and solved rate
  problem_cluster_emotion_summary per semantic problem cluster: frustration/
                                 confusion/happiness rate — which problems
                                 cause the most of each emotion
  reply_type_by_outcome          counts of reply-types grouped by outcome
  reply_type_solved_rate         per reply-type: solved-rate among threads
                                 that contain that reply-type
  emotion_by_outcome             RQ3: thread counts per emotion x outcome
  emotion_presence_by_outcome    RQ3: share of threads showing each emotion
  frustration_by_outcome         thread frustration presence x outcome
  replies_by_outcome             reply-count distribution per outcome
"""

import pandas as pd

from src import config
from src.analysis.commun_problems import PROBLEM_TOPIC_LABELS, REQUEST_TYPE_LABELS

EMOTION_LABELS = list(config.EMOTION_LABELS)  # ["Frustration", "Confusion", "Happiness"]

OUTCOMES = list(config.OUTCOME_LABELS)  # ["solved", "unsolved", "unknown"]
REPLY_TYPE_LABELS = config.REPLY_TYPE_LABELS


def _order(df_index):
    return [o for o in OUTCOMES if o in list(df_index)]


def wilson_ci(successes, n, z=1.96):
    """95% Wilson score interval for a proportion.

    Reported next to every solved rate because the per-group denominators here
    are small (7-32 threads): "Clones is 50% solved" is 6 threads out of 12, and
    a bare percentage invites reading that as a finding. Wilson rather than the
    normal approximation because it stays inside [0, 1] at these sample sizes.
    No scipy dependency — z is the fixed 95% constant.
    """
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    margin = (z * ((p * (1 - p) / n + z**2 / (4 * n**2)) ** 0.5)) / denom
    return (round(max(0.0, centre - margin), 3), round(min(1.0, centre + margin), 3))


def _label_group_summary(thread_features, labels, prefix, name):
    """Shared body of the two RQ1 tables.

    One row per label: thread count, share of the corpus, the solved/unsolved
    outcome split among threads carrying that label, and reply volume. Labels
    are multi-label, so rows overlap and the counts do not sum to the corpus
    size.
    """
    rows = []
    total = len(thread_features)
    for label in labels:
        col = f"{prefix}{label}"
        if col not in thread_features.columns:
            continue
        sub = thread_features[thread_features[col]]
        n = len(sub)
        row = {
            name: label,
            "n_threads": n,
            "share_of_threads": round(n / total, 3) if total else 0.0,
        }
        vc = sub["outcome"].value_counts(normalize=True) if n else pd.Series(dtype=float)
        for o in OUTCOMES:
            row[f"{o}_rate"] = round(float(vc.get(o, 0.0)), 3)
        n_solved = int((sub["outcome"] == "solved").sum()) if n else 0
        lo, hi = wilson_ci(n_solved, n)
        row["solved_ci95"] = f"[{lo:.2f}, {hi:.2f}]"
        row["mean_replies"] = round(float(sub["n_replies"].mean()), 2) if n else 0.0
        row["median_replies"] = float(sub["n_replies"].median()) if n else 0.0
        row["total_replies"] = int(sub["n_replies"].sum()) if n else 0
        rows.append(row)
    return (
        pd.DataFrame(rows)
        .sort_values("n_threads", ascending=False)
        .reset_index(drop=True)
    )


def problem_topic_summary(thread_features):
    """RQ1 headline table: per problem topic, how common it is, how often it
    gets solved, and how many replies it attracts.

    A low solved rate combined with a high reply count is the signal the paper
    is after — a problem type children keep discussing without resolving.
    """
    return _label_group_summary(
        thread_features, PROBLEM_TOPIC_LABELS, "topic_", "problem_topic"
    )


def request_type_summary(thread_features):
    """RQ1, second dimension: the paper's example groups (debugging problem,
    block/API question, project feedback, general help request)."""
    return _label_group_summary(
        thread_features, REQUEST_TYPE_LABELS, "request_", "request_type"
    )


def problem_cluster_summary(thread_features):
    """Priority 3: per problem cluster, solved/unsolved/unknown counts and
    solved rate. cluster_id is mutually exclusive per thread (unlike the
    multi-label problem_topics above), so this groups by cluster_id directly
    rather than reusing _label_group_summary's per-label boolean-column
    pattern — a plain groupby guarantees n_threads sums to the corpus size,
    which the multi-label pattern doesn't by construction.

    solved_rate = solved_threads / number_of_threads (all threads, including
    unknown — project documentation's preferred definition). solved_rate_known =
    solved_threads / (solved_threads + unsolved_threads), a separate column
    (never a silently-swapped denominator) that excludes threads with no
    outcome evidence, NA where that denominator is 0.
    """
    rows = []
    for cluster_id, sub in thread_features.groupby("cluster_id"):
        n = len(sub)
        vc = sub["outcome"].value_counts()
        solved = int(vc.get("solved", 0))
        unsolved = int(vc.get("unsolved", 0))
        unknown = int(vc.get("unknown", 0))
        lo, hi = wilson_ci(solved, n)
        known_denom = solved + unsolved
        rows.append({
            "cluster_id": int(cluster_id),
            "problem_label": sub["problem_label"].iloc[0],
            "number_of_threads": n,
            "solved_threads": solved,
            "unsolved_threads": unsolved,
            "unknown_threads": unknown,
            "solved_rate": round(solved / n, 3) if n else 0.0,
            "solved_rate_known": (
                round(solved / known_denom, 3) if known_denom else pd.NA
            ),
            "solved_ci95": f"[{lo:.2f}, {hi:.2f}]",
            "mean_replies": round(float(sub["n_replies"].mean()), 2) if n else 0.0,
        })
    return (
        pd.DataFrame(rows)
        .sort_values("number_of_threads", ascending=False)
        .reset_index(drop=True)
    )


def problem_cluster_reply_type_summary(thread_features):
    """Sum of each reply type's occurrences per problem cluster — reply-type
    composition by problem set. Answers "what kind of help do threads about
    this problem tend to get", as a companion to reply_type_solved_rate
    (which answers "which reply type goes with a higher solved rate",
    overall rather than per-cluster).
    """
    n_cols = [f"n_{label}" for label in REPLY_TYPE_LABELS]
    grouped = (
        thread_features.groupby(["cluster_id", "problem_label"])[n_cols]
        .sum()
        .reset_index()
    )
    grouped.columns = [
        c[2:] if c in n_cols else c for c in grouped.columns
    ]  # strip "n_" from the reply-type columns only
    return grouped.sort_values("cluster_id").reset_index(drop=True)


def reply_type_by_outcome(thread_features, normalize=False):
    """Total reply-type occurrences (summed over threads) grouped by outcome.

    Rows = reply-type, cols = outcome. normalize=True -> column shares (what
    fraction of an outcome's replies are of each type).
    """
    n_cols = [f"n_{label}" for label in REPLY_TYPE_LABELS]
    grouped = thread_features.groupby("outcome")[n_cols].sum().T
    grouped.index = [c[2:] for c in grouped.index]  # strip "n_"
    grouped = grouped.reindex(columns=_order(grouped.columns), fill_value=0)
    if normalize:
        grouped = grouped.div(grouped.sum(axis=0), axis=1).fillna(0).round(3)
    return grouped


def reply_type_solved_rate(thread_features):
    """For each reply-type: among threads containing >=1 reply of that type,
    what share are solved / unsolved / unknown. Answers the headline question
    'which reply types go with a higher solved rate?'.
    """
    rows = []
    total = len(thread_features)
    for label in REPLY_TYPE_LABELS:
        mask = thread_features[f"has_{label}"]
        sub = thread_features[mask]
        n = len(sub)
        row = {"reply_type": label, "n_threads_with": n,
               "share_of_threads": round(n / total, 3) if total else 0}
        vc = sub["outcome"].value_counts(normalize=True) if n else pd.Series(dtype=float)
        for o in OUTCOMES:
            row[f"{o}_rate"] = round(float(vc.get(o, 0.0)), 3)
        rows.append(row)
    return pd.DataFrame(rows)


def emotion_by_outcome(thread_features, normalize=False):
    """RQ3: number of threads showing each emotion, grouped by outcome.

    Rows = emotion label, cols = outcome. Emotion is one LLM judgment per
    thread (not a per-post count, see emotion_detection.py), so this is a
    thread count, not a signal count; normalize=True gives the share of an
    outcome's emotion-carrying threads that fall in each category.
    """
    has_cols = [f"has_{label}" for label in EMOTION_LABELS]
    grouped = thread_features.groupby("outcome")[has_cols].sum().T
    grouped.index = [c[4:] for c in grouped.index]  # strip "has_"
    grouped = grouped.reindex(columns=_order(grouped.columns), fill_value=0)
    if normalize:
        grouped = grouped.div(grouped.sum(axis=0), axis=1).fillna(0).round(3)
    return grouped


def emotion_presence_by_outcome(thread_features):
    """RQ3: share of threads in each outcome that contain at least one signal
    of each emotion. Length-independent, unlike raw signal counts."""
    rows = []
    for label in EMOTION_LABELS:
        col = f"has_{label}"
        if col not in thread_features.columns:
            continue
        row = {"emotion": label}
        for outcome in _order(thread_features["outcome"].unique()):
            sub = thread_features[thread_features["outcome"] == outcome]
            row[outcome] = round(float(sub[col].mean()), 3) if len(sub) else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def frustration_by_outcome(thread_features, normalize=False):
    """Thread-level frustration presence x outcome cross-tab."""
    ct = pd.crosstab(
        thread_features["has_Frustration"],
        thread_features["outcome"],
        normalize="columns" if normalize else False,
    )
    ct = ct.reindex(columns=_order(ct.columns), fill_value=0)
    if normalize:
        ct = ct.round(3)
    return ct


def replies_by_outcome(thread_features):
    """Reply-count distribution per outcome (mean/median/n) — does more
    discussion go with solved or unsolved?"""
    g = thread_features.groupby("outcome")["n_replies"].agg(
        ["count", "mean", "median", "min", "max"]
    ).round(2)
    return g.reindex(_order(g.index))


def problem_cluster_emotion_summary(thread_features):
    """Which problem clusters are associated with the most frustration,
    confusion, or happiness (quick-solve positive reaction) — the
    cluster-x-emotion relationship, same groupby-by-cluster_id shape as
    problem_cluster_summary (clusters are mutually exclusive per thread, so
    this is a direct groupby rather than the multi-label boolean-column
    pattern used for problem_topics).
    """
    rows = []
    for cluster_id, sub in thread_features.groupby("cluster_id"):
        n = len(sub)
        row = {
            "cluster_id": int(cluster_id),
            "problem_label": sub["problem_label"].iloc[0],
            "number_of_threads": n,
        }
        for label in EMOTION_LABELS:
            col = f"has_{label}"
            row[f"{label.lower()}_rate"] = round(float(sub[col].mean()), 3) if n else 0.0
        rows.append(row)
    return (
        pd.DataFrame(rows)
        .sort_values("number_of_threads", ascending=False)
        .reset_index(drop=True)
    )


def summary(thread_features):
    """Print all four analyses. Returns a dict of the frames."""
    out = {
        "outcome_counts": thread_features["outcome"].value_counts(),
        "problem_topic_summary": problem_topic_summary(thread_features),
        "request_type_summary": request_type_summary(thread_features),
        "problem_cluster_summary": problem_cluster_summary(thread_features),
        "problem_cluster_reply_type_summary": problem_cluster_reply_type_summary(thread_features),
        "problem_cluster_emotion_summary": problem_cluster_emotion_summary(thread_features),
        "reply_type_by_outcome": reply_type_by_outcome(thread_features),
        "reply_type_by_outcome_norm": reply_type_by_outcome(thread_features, normalize=True),
        "reply_type_solved_rate": reply_type_solved_rate(thread_features),
        "emotion_by_outcome": emotion_by_outcome(thread_features),
        "emotion_by_outcome_norm": emotion_by_outcome(thread_features, normalize=True),
        "emotion_presence_by_outcome": emotion_presence_by_outcome(thread_features),
        "frustration_by_outcome": frustration_by_outcome(thread_features),
        "replies_by_outcome": replies_by_outcome(thread_features),
    }
    return out


if __name__ == "__main__":
    from src.analysis.pipeline import run

    _, tf = run("data/sample_topics.csv", "data/sample_each_topic.csv")
    res = summary(tf)
    for name, frame in res.items():
        print(f"\n===== {name} =====")
        print(frame)

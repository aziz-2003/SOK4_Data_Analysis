import pandas as pd

from src import config
from src.analysis.commun_problems import PROBLEM_TOPIC_LABELS, REQUEST_TYPE_LABELS

EMOTION_LABELS = list(config.EMOTION_LABELS)

OUTCOMES = list(config.OUTCOME_LABELS)
REPLY_TYPE_LABELS = config.REPLY_TYPE_LABELS


def _order(df_index):
    return [o for o in OUTCOMES if o in list(df_index)]


def wilson_ci(successes, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    margin = (z * ((p * (1 - p) / n + z**2 / (4 * n**2)) ** 0.5)) / denom
    return (round(max(0.0, centre - margin), 3), round(min(1.0, centre + margin), 3))


def _label_group_summary(thread_features, labels, prefix, name):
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
    return _label_group_summary(
        thread_features, PROBLEM_TOPIC_LABELS, "topic_", "problem_topic"
    )


def request_type_summary(thread_features):
    return _label_group_summary(
        thread_features, REQUEST_TYPE_LABELS, "request_", "request_type"
    )


def problem_cluster_summary(thread_features):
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
    n_cols = [f"n_{label}" for label in REPLY_TYPE_LABELS]
    grouped = (
        thread_features.groupby(["cluster_id", "problem_label"])[n_cols]
        .sum()
        .reset_index()
    )
    grouped.columns = [
        c[2:] if c in n_cols else c for c in grouped.columns
    ]
    return grouped.sort_values("cluster_id").reset_index(drop=True)


def reply_type_by_outcome(thread_features, normalize=False):
    n_cols = [f"n_{label}" for label in REPLY_TYPE_LABELS]
    grouped = thread_features.groupby("outcome")[n_cols].sum().T
    grouped.index = [c[2:] for c in grouped.index]
    grouped = grouped.reindex(columns=_order(grouped.columns), fill_value=0)
    if normalize:
        grouped = grouped.div(grouped.sum(axis=0), axis=1).fillna(0).round(3)
    return grouped


def reply_type_solved_rate(thread_features):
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
    has_cols = [f"has_{label}" for label in EMOTION_LABELS]
    grouped = thread_features.groupby("outcome")[has_cols].sum().T
    grouped.index = [c[4:] for c in grouped.index]
    grouped = grouped.reindex(columns=_order(grouped.columns), fill_value=0)
    if normalize:
        grouped = grouped.div(grouped.sum(axis=0), axis=1).fillna(0).round(3)
    return grouped


def emotion_presence_by_outcome(thread_features):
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
    g = thread_features.groupby("outcome")["n_replies"].agg(
        ["count", "mean", "median", "min", "max"]
    ).round(2)
    return g.reindex(_order(g.index))


def problem_cluster_emotion_summary(thread_features):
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

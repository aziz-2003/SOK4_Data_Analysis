"""
Step 4: correlation analysis between labels and thread outcome.

All analyses use the 3-way outcome (solved / unsolved / unclear), not a binary
solved flag, per the spec. Operates on the thread-level feature table from
pipeline.build_thread_features.

Provides:
  reply_type_by_outcome        counts of reply-types grouped by outcome
  reply_type_solved_rate       per reply-type: solved-rate among threads that
                               contain that reply-type (the headline question)
  frustration_by_outcome       thread frustration presence x outcome
  replies_by_outcome           reply-count distribution per outcome
"""

import pandas as pd

from src import config

OUTCOMES = ["solved", "unsolved", "unclear"]
REPLY_TYPE_LABELS = list(config.REPLY_TYPE_RULES.keys()) + [config.REPLY_TYPE_FALLBACK]


def _order(df_index):
    return [o for o in OUTCOMES if o in list(df_index)]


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
    what share are solved / unsolved / unclear. Answers the headline question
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


def frustration_by_outcome(thread_features, normalize=False):
    """Thread-level frustration presence x outcome cross-tab."""
    ct = pd.crosstab(
        thread_features["has_frustration"],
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


def summary(thread_features):
    """Print all four analyses. Returns a dict of the frames."""
    out = {
        "outcome_counts": thread_features["outcome"].value_counts(),
        "reply_type_by_outcome": reply_type_by_outcome(thread_features),
        "reply_type_by_outcome_norm": reply_type_by_outcome(thread_features, normalize=True),
        "reply_type_solved_rate": reply_type_solved_rate(thread_features),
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

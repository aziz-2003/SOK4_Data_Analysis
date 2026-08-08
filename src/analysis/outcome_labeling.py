"""
Step 1 of the pipeline: thread OUTCOME labeling (solved / unsolved / unclear).

Runs BEFORE reply-type / emotion analysis because it is the target variable for
the later correlation ("which reply types go with a higher solved rate?").

Rules (keyword-based, from src.config.OUTCOME_SIGNALS), scanned over the posts
AFTER the initial post:

  * OP-priority: a confirmation from the original poster is the most reliable
    signal that *their* problem was (not) resolved, so OP posts are considered
    first. Only if the OP never gives a signal do we fall back to any post.
  * last-signal-wins: if a solved signal is later contradicted by an
    "it still doesn't work" (the paper's ordering pitfall), the later signal
    decides. Implemented by walking posts in order and keeping the last hit.
  * bare "thanks" is NOT a solved signal (see config) -> stays unclear.
"""

import pandas as pd

from src import config
from src.utils.helpers import normalize_text, matched_phrases


def _signal_for_post(text):
    """Return ('solved'|'unsolved', matched_phrases) or (None, [])."""
    norm = normalize_text(text)
    solved_hits = matched_phrases(norm, config.OUTCOME_SIGNALS["solved"])
    unsolved_hits = matched_phrases(norm, config.OUTCOME_SIGNALS["unsolved"])
    # unsolved takes precedence *within a single post* ("that helped at first
    # but it still doesn't work") -> the post is expressing an unresolved state.
    if unsolved_hits:
        return "unsolved", unsolved_hits
    if solved_hits:
        return "solved", solved_hits
    return None, []


def label_thread_outcome(thread_posts):
    """Label one thread. `thread_posts` is a per-thread frame (already tidy).

    Returns dict: outcome, outcome_reason.
    """
    posts = thread_posts.sort_values("post_order")
    replies = posts[~posts["is_initial_post"]]

    op_signal = None
    op_reason = None
    any_signal = None
    any_reason = None

    for _, row in replies.iterrows():
        signal, hits = _signal_for_post(row["post"])
        if signal is None:
            continue
        any_signal, any_reason = signal, hits            # last-wins overall
        if bool(row.get("is_op_post", False)):
            op_signal, op_reason = signal, hits          # last-wins among OP

    if op_signal is not None:
        return {"outcome": op_signal,
                "outcome_reason": f"op:{'|'.join(op_reason)}"}
    if any_signal is not None:
        return {"outcome": any_signal,
                "outcome_reason": f"other:{'|'.join(any_reason)}"}
    return {"outcome": "unclear", "outcome_reason": ""}


def label_all_outcomes(posts_df):
    """Return a per-thread frame: topic_id, title, poster, outcome,
    outcome_reason, n_posts, n_replies."""
    rows = []
    for topic_id, group in posts_df.groupby("topic_id"):
        res = label_thread_outcome(group)
        first = group.iloc[0]
        rows.append({
            "topic_id": topic_id,
            "title": first.get("title"),
            "poster": first.get("poster"),
            "outcome": res["outcome"],
            "outcome_reason": res["outcome_reason"],
            "n_posts": len(group),
            "n_replies": int((~group["is_initial_post"]).sum()),
        })
    return pd.DataFrame(rows).sort_values("topic_id").reset_index(drop=True)


if __name__ == "__main__":
    from src.preprocessing.clean_posts import load_structured_posts

    posts = load_structured_posts("data/sample_topics.csv", "data/sample_each_topic.csv")
    outcomes = label_all_outcomes(posts)
    print(outcomes.to_string())
    print("\noutcome counts:\n", outcomes["outcome"].value_counts())

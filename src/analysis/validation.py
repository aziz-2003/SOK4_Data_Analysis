"""
Step 6: manual-validation support (the paper's spot-check + inter-coder step).

export_validation_sample() writes a CSV of posts with the auto-suggested labels
and BLANK gold columns for a human coder to fill in:
    gold_outcome, gold_reply_types, gold_frustration, gold_confusion,
    gold_happiness

Because reply-type is the noisiest labeler, the sample over-weights replies (it
is where disagreements teach us the most about whether the rules are good enough
or an LLM pass is worth it). Outcome and the three emotions are thread-level
judgments (outcome_labeling.py, emotion_detection.py), so every row of a
thread carries the same auto_* value for those columns, same as
auto_outcome_thread already did.

compute_agreement() compares a filled-in sheet against the auto labels and
reports simple agreement per task (and per-label F1 for reply-type). Two coders
can each fill a copy; agreement between them is the inter-coder reliability.
"""

import ast

import pandas as pd


def export_validation_sample(
    posts_labeled,
    thread_outcomes,
    thread_emotions,
    out_path="data/validation_sample.csv",
    n_replies=40,
    n_initial=10,
    seed=42,
    overwrite=False,
):
    """Write a manual-coding sheet. Mixes replies (majority) with initial posts
    so the outcome/emotion context is visible.

    Refuses to overwrite an existing sheet that already has ANY human gold
    labels unless overwrite=True — re-exporting would destroy manual coding
    work. Returns the path either way.
    """
    if not overwrite and _has_gold_labels(out_path):
        print(f"{out_path} already has gold labels — not overwriting "
              f"(pass overwrite=True to force a fresh sample).")
        return out_path

    outcome_map = thread_outcomes.set_index("topic_id")["outcome"].to_dict()
    emotions_by_topic = thread_emotions.set_index("topic_id")

    df = posts_labeled.copy()
    df["auto_outcome_thread"] = df["topic_id"].map(outcome_map)
    df["auto_reply_types"] = df["reply_types"].apply(
        lambda x: "; ".join(x) if isinstance(x, list) else ""
    )
    df["auto_frustration"] = df["topic_id"].map(emotions_by_topic["frustration"])
    df["auto_confusion"] = df["topic_id"].map(emotions_by_topic["confusion"])
    df["auto_happiness"] = df["topic_id"].map(emotions_by_topic["happiness"])

    replies = df[~df["is_initial_post"]]
    initials = df[df["is_initial_post"]]

    take_replies = replies.sample(min(n_replies, len(replies)), random_state=seed)
    take_initials = initials.sample(min(n_initial, len(initials)), random_state=seed)
    sample = pd.concat([take_replies, take_initials]).sort_values(
        ["topic_id", "post_order"]
    )

    cols = [
        "topic_id", "post_order", "user", "is_initial_post", "post",
        "auto_outcome_thread", "auto_reply_types",
        "auto_frustration", "auto_confusion", "auto_happiness",
    ]
    sheet = sample[cols].copy()
    # blank gold columns for the human coder
    sheet["gold_outcome"] = ""          # solved/unsolved, binary (thread-level)
    sheet["gold_reply_types"] = ""      # "; "-separated labels (replies only)
    sheet["gold_frustration"] = ""      # True/False, thread-level
    sheet["gold_confusion"] = ""        # True/False, thread-level
    sheet["gold_happiness"] = ""        # True/False, thread-level

    sheet.to_csv(out_path, index=False)
    return out_path


def _has_gold_labels(path):
    """True if the sheet at `path` exists and has any non-empty gold_* cell."""
    import os
    if not os.path.exists(path):
        return False
    try:
        df = pd.read_csv(path, dtype=str).fillna("")
    except Exception:
        return False
    for col in ("gold_outcome", "gold_reply_types", "gold_frustration",
                "gold_confusion", "gold_happiness"):
        if col in df.columns and df[col].astype(str).str.strip().ne("").any():
            return True
    return False


def compute_agreement(filled_path="data/validation_sample.csv"):
    """Compare filled gold columns against auto labels. Rows with an empty gold
    cell are skipped for that task. Returns a dict of metrics."""
    # read as str so empty gold cells stay "" instead of becoming NaN floats
    df = pd.read_csv(filled_path, dtype=str).fillna("")
    for col in ("gold_outcome", "gold_reply_types", "gold_frustration",
                "gold_confusion", "gold_happiness"):
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()
    is_reply = df["is_initial_post"].astype(str).str.strip().str.lower().ne("true")
    results = {}

    # --- reply-type (multi-label) F1 over replies with a gold value ---
    rt = df[is_reply & df["gold_reply_types"].ne("")]
    if len(rt):
        tp = fp = fn = 0
        exact = 0
        for _, r in rt.iterrows():
            auto = _to_set(r["auto_reply_types"])
            gold = _to_set(r["gold_reply_types"])
            tp += len(auto & gold)
            fp += len(auto - gold)
            fn += len(gold - auto)
            exact += int(auto == gold)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        results["reply_type"] = {
            "n": len(rt), "precision": round(prec, 3), "recall": round(rec, 3),
            "micro_f1": round(f1, 3), "exact_match": round(exact / len(rt), 3),
        }

    # --- emotion (binary, thread-level) accuracy, one per label ---
    for task, gold_col, auto_col in (
        ("frustration", "gold_frustration", "auto_frustration"),
        ("confusion", "gold_confusion", "auto_confusion"),
        ("happiness", "gold_happiness", "auto_happiness"),
    ):
        sub = df[df[gold_col].ne("")].copy() if gold_col in df.columns else df.iloc[0:0]
        if len(sub):
            gold = sub[gold_col].apply(_to_bool)
            auto = sub[auto_col].apply(_to_bool)
            results[task] = {
                "n": int(len(sub)), "accuracy": round(float((gold == auto).mean()), 3),
            }

    # --- outcome (thread-level) accuracy over labeled rows ---
    oc = df[df["gold_outcome"].ne("")]
    if len(oc):
        acc = (oc["gold_outcome"].str.lower()
               == oc["auto_outcome_thread"].astype(str).str.strip().str.lower()).mean()
        results["outcome"] = {"n": int(len(oc)), "accuracy": round(float(acc), 3)}

    if not results:
        return {"note": "no gold labels filled in yet — run label_samples.py first"}
    return results


def _to_set(value):
    if not isinstance(value, str) or not value.strip():
        return set()
    if value.strip().startswith("["):  # tolerate a python list literal
        try:
            return set(ast.literal_eval(value))
        except (ValueError, SyntaxError):
            pass
    return {p.strip() for p in value.split(";") if p.strip()}


def _to_bool(value):
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


if __name__ == "__main__":
    from src.analysis.emotion_detection import label_all_emotions
    from src.analysis.outcome_labeling import label_all_outcomes
    from src.analysis.pipeline import run

    posts_labeled, _ = run("data/sample_topics.csv", "data/sample_each_topic.csv")
    outcomes = label_all_outcomes(posts_labeled)
    emotions = label_all_emotions(posts_labeled, outcomes)
    path = export_validation_sample(posts_labeled, outcomes, emotions,
                                    out_path="data/validation_sample.csv")
    print("wrote", path)

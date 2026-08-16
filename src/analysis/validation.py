import ast

import pandas as pd


def export_validation_sample(
    posts_labeled,
    thread_outcomes,
    thread_emotions,
    thread_problem_topics=None,
    out_path="data/validation_sample.csv",
    n_replies=40,
    n_initial=10,
    seed=42,
    overwrite=False,
):
    if not overwrite and _has_gold_labels(out_path):
        print(f"{out_path} already has gold labels — not overwriting "
              f"(pass overwrite=True to force a fresh sample).")
        return out_path

    outcome_map = thread_outcomes.set_index("topic_id")["outcome"].to_dict()
    emotions_by_topic = thread_emotions.set_index("topic_id")

    topics_map = {}
    if thread_problem_topics is not None:
        topics_map = (
            thread_problem_topics.set_index("topic_id")["problem_topics"]
            .apply(lambda v: "; ".join(v) if isinstance(v, list) else "")
            .to_dict()
        )

    df = posts_labeled.copy()
    df["auto_outcome_thread"] = df["topic_id"].map(outcome_map)
    df["auto_reply_types"] = df["reply_types"].apply(
        lambda x: "; ".join(x) if isinstance(x, list) else ""
    )
    df["auto_problem_topics"] = [
        topics_map.get(topic_id, "") if initial else ""
        for topic_id, initial in zip(df["topic_id"], df["is_initial_post"])
    ]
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
        "auto_outcome_thread", "auto_reply_types", "auto_problem_topics",
        "auto_frustration", "auto_confusion", "auto_happiness",
    ]
    sheet = sample[cols].copy()
    sheet["gold_outcome"] = ""
    sheet["gold_reply_types"] = ""
    sheet["gold_problem_topics"] = ""
    sheet["gold_frustration"] = ""
    sheet["gold_confusion"] = ""
    sheet["gold_happiness"] = ""

    sheet.to_csv(out_path, index=False)
    return out_path


def _has_gold_labels(path):
    import os
    if not os.path.exists(path):
        return False
    try:
        df = pd.read_csv(path, dtype=str).fillna("")
    except Exception:
        return False
    for col in ("gold_outcome", "gold_reply_types", "gold_problem_topics",
                "gold_frustration", "gold_confusion", "gold_happiness"):
        if col in df.columns and df[col].astype(str).str.strip().ne("").any():
            return True
    return False


def compute_agreement(filled_path="data/validation_sample.csv"):
    df = pd.read_csv(filled_path, dtype=str).fillna("")
    for col in ("gold_outcome", "gold_reply_types", "gold_problem_topics",
                "gold_frustration", "gold_confusion", "gold_happiness"):
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()
    is_reply = df["is_initial_post"].astype(str).str.strip().str.lower().ne("true")
    results = {}

    rt = df[is_reply & df["gold_reply_types"].ne("")]
    if len(rt):
        results["reply_type"] = _multilabel_scores(
            rt, "auto_reply_types", "gold_reply_types"
        )

    if "gold_problem_topics" in df.columns:
        pt = df[~is_reply & df["gold_problem_topics"].ne("")]
        if len(pt):
            results["problem_topic"] = _multilabel_scores(
                pt, "auto_problem_topics", "gold_problem_topics"
            )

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

    oc = df[df["gold_outcome"].ne("")]
    if len(oc):
        acc = (oc["gold_outcome"].str.lower()
               == oc["auto_outcome_thread"].astype(str).str.strip().str.lower()).mean()
        results["outcome"] = {"n": int(len(oc)), "accuracy": round(float(acc), 3)}

    if not results:
        return {"note": "no gold labels filled in yet — run label_samples.py first"}
    return results


def _multilabel_scores(frame, auto_col, gold_col):
    tp = fp = fn = 0
    exact = 0
    for _, r in frame.iterrows():
        auto = _to_set(r[auto_col])
        gold = _to_set(r[gold_col])
        tp += len(auto & gold)
        fp += len(auto - gold)
        fn += len(gold - auto)
        exact += int(auto == gold)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {
        "n": len(frame), "precision": round(prec, 3), "recall": round(rec, 3),
        "micro_f1": round(f1, 3), "exact_match": round(exact / len(frame), 3),
    }


def _to_set(value):
    if not isinstance(value, str) or not value.strip():
        return set()
    if value.strip().startswith("["):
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
    from src.analysis.problem_topic_llm import label_all_problem_topics

    posts_labeled, _ = run("data/sample_topics.csv", "data/sample_each_topic.csv")
    outcomes = label_all_outcomes(posts_labeled)
    emotions = label_all_emotions(posts_labeled, outcomes)
    problem_topics = label_all_problem_topics(posts_labeled)
    path = export_validation_sample(posts_labeled, outcomes, emotions,
                                    problem_topics,
                                    out_path="data/validation_sample.csv")
    print("wrote", path)

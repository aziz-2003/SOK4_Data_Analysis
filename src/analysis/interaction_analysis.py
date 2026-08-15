from src import config
from src.utils.helpers import matched_phrases, normalize_text


def label_reply_type(text):
    norm = normalize_text(text)
    words = norm.split()

    labels_evidence = _match_labels(norm)

    if config.CODE_BLOCK_MARKERS[0].lower() in norm:
        cs = "Concrete Suggestion"
        merged = labels_evidence.get(cs, []) + ["[code block]"]
        labels_evidence[cs] = list(dict.fromkeys(merged))

    cq = "Clarification Question"
    strong = matched_phrases(norm, config.CLARIFICATION_STRONG)
    if strong:
        merged = labels_evidence.get(cq, []) + strong
        labels_evidence[cq] = list(dict.fromkeys(merged))
    elif cq in labels_evidence and "?" not in norm:
        labels_evidence.pop(cq)

    if not labels_evidence and "?" in norm:
        labels_evidence[cq] = ["[question mark]"]

    stripped = norm.strip()
    if not labels_evidence and (
        stripped in config.SHORT_REPLY_TOKENS
        or len(words) <= config.SHORT_REPLY_MAX_WORDS
    ):
        return [config.REPLY_TYPE_FALLBACK], {}

    if not labels_evidence:
        return [config.REPLY_TYPE_FALLBACK], {}

    return list(labels_evidence.keys()), labels_evidence


def _match_labels(norm):
    out = {}
    for label, phrases in config.REPLY_TYPE_RULES.items():
        hits = matched_phrases(norm, phrases)
        if hits:
            out[label] = hits
    return out


def label_all_reply_types(posts_df, labeler=None):
    df = posts_df.copy()
    is_reply = ~df["is_initial_post"]

    if labeler is None:
        from src.analysis.reply_type_llm import label_reply_types_batch
        batch_results = iter(label_reply_types_batch(df.loc[is_reply, "post"].tolist()))
    else:
        batch_results = None

    labels_col = []
    evidence_col = []
    for _, row in df.iterrows():
        if row["is_initial_post"]:
            labels_col.append([])
            evidence_col.append({})
            continue
        labels, evidence = next(batch_results) if batch_results is not None \
            else labeler(row["post"])

        if row.get("is_op_post"):
            if labels == [config.REPLY_TYPE_FALLBACK]:
                labels = [config.REPLY_TYPE_OP_FOLLOWUP]
            else:
                labels = labels + [config.REPLY_TYPE_OP_FOLLOWUP]
            evidence = {**evidence, config.REPLY_TYPE_OP_FOLLOWUP: ["[thread author]"]}

        labels_col.append(labels)
        evidence_col.append(evidence)
    df["reply_types"] = labels_col
    df["reply_type_evidence"] = evidence_col
    return df


if __name__ == "__main__":
    from src.preprocessing.clean_posts import load_structured_posts

    posts = load_structured_posts("data/sample_topics.csv", "data/sample_each_topic.csv")
    labeled = label_all_reply_types(posts)
    replies = labeled[~labeled["is_initial_post"]]
    exploded = replies.explode("reply_types")
    print("reply-type counts:\n", exploded["reply_types"].value_counts())

"""
Step 2 of the pipeline: REPLY-TYPE labeling (multi-label, 5 paper labels).

Labels (from src.config.REPLY_TYPE_RULES + fallback):
  Concrete Suggestion, Explanation, Clarification Question,
  Encouragement / Positive Reaction, Off-topic / Unclear

DEFAULT LABELER IS THE LLM (Groq, see reply_type_llm.py), not the rule-based
`label_reply_type` below — the rules only scored F1 0.57-0.60 on the gold
sample, with Clarification Question and Encouragement essentially unreachable
by keywords (semantic judgments). `label_reply_type`/`_match_labels` stay
here as a reusable, explicitly-invokable alternative
(`label_all_reply_types(posts_df, labeler=label_reply_type)`), not deleted,
since they're still the only fully offline/deterministic path and the
historical F1 comparison depends on them.

Notes on the rule-based path specifically
  * Multi-label: a reply keeps every label whose rule fires
    (e.g. "try this because ..." -> Concrete Suggestion + Explanation).
  * Clarification Question requires BOTH a hint phrase AND a '?'.
  * Very short / low-content replies ("+1", "same") short-circuit to
    Off-topic / Unclear.

Only replies are labeled either way; the initial post is the question, not a
reply. OP Follow-up (the 6th, structural label) is applied in
label_all_reply_types regardless of which text labeler is used.
"""


from src import config
from src.utils.helpers import matched_phrases, normalize_text


def label_reply_type(text):
    """Return (labels: list[str], evidence: dict[label -> matched phrases])."""
    norm = normalize_text(text)
    words = norm.split()

    labels_evidence = _match_labels(norm)

    # Structural rule 1: a reply that posts a Scratch script IS concrete help,
    # whatever its prose says. Phrase rules miss these entirely — many such
    # replies are code with no sentence around it at all.
    if config.CODE_BLOCK_MARKERS[0].lower() in norm:
        cs = "Concrete Suggestion"
        merged = labels_evidence.get(cs, []) + ["[code block]"]
        labels_evidence[cs] = list(dict.fromkeys(merged))

    # Clarification Question: two independent trigger paths.
    #   strong phrases  -> count as a question regardless of '?'
    #   regular phrases -> only count when a '?' is present
    cq = "Clarification Question"
    strong = matched_phrases(norm, config.CLARIFICATION_STRONG)
    if strong:
        merged = labels_evidence.get(cq, []) + strong
        labels_evidence[cq] = list(dict.fromkeys(merged))  # de-dup, keep order
    elif cq in labels_evidence and "?" not in norm:
        labels_evidence.pop(cq)

    # Structural rule 2: an otherwise-unmatched reply that asks a question is a
    # clarification question. The phrase list only covers the openings we
    # anticipated ("what exactly", "have you tried"); children ask plenty of
    # others ("Was your project a remix?"). Applied only when no other label
    # fired, so it never overrides a suggestion or explanation that happens to
    # contain a question mark.
    if not labels_evidence and "?" in norm:
        labels_evidence[cq] = ["[question mark]"]

    # short / low-content replies -> Off-topic / Unclear (unless a rule fired,
    # including the strong-clarification path above)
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
    """Return {label: [matched phrases]} for every rule that fires."""
    out = {}
    for label, phrases in config.REPLY_TYPE_RULES.items():
        hits = matched_phrases(norm, phrases)
        if hits:
            out[label] = hits
    return out


def label_all_reply_types(posts_df, labeler=None):
    """Add reply-type columns to a copy of the post frame (replies only get
    labels; initial posts are left with an empty label list).

    `labeler` is a callable text -> (labels, evidence); defaults to None,
    meaning the LLM (Groq) labeler in reply_type_llm.py — used via its batch
    path (label_reply_types_batch) so cache-miss replies are classified in
    parallel instead of one Groq call at a time (matters a lot once a
    corpus has thousands of replies). Pass `labeler=label_reply_type` for
    the rule-based path instead, which runs the normal per-row loop since
    it's a local computation with nothing to parallelize.
    """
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

        # OP Follow-up is structural — it depends on who wrote the reply, not on
        # its wording, so it is applied here rather than inside the text
        # labeler. It replaces a bare fallback (an OP reply with no support
        # content is a follow-up, not off-topic noise) and is added alongside
        # any support label that did fire.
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

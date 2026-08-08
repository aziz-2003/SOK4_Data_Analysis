"""
LLM reply-type labeler (Claude Haiku 4.5) — drop-in for the rule-based
`interaction_analysis.label_reply_type`.

Same signature: `label_reply_type_llm(text) -> (labels, evidence)`, so it plugs
straight into `label_all_reply_types(posts_df, labeler=...)`.

Why this exists: the rule-based labeler scored F1 0.57 on the 40 gold replies,
with Clarification Question (recall 0.10) and Encouragement (recall 0.43)
essentially unreachable by keywords — those are semantic judgments. This pass
hands reply-type (only) to Haiku; outcome + frustration stay rule-based.

Design notes
  * Structured outputs (a boolean per label) guarantee a valid multi-label
    result — no parsing of free text, every label explicitly decided.
  * The 5 labels and their definitions come from the paper (see src.config).
  * Haiku 4.5 does not support adaptive thinking / effort, so neither is set.
  * The label definitions live in a cached system prompt (stable across every
    reply); only the reply text varies per request.

Auth: needs ANTHROPIC_API_KEY in the environment, or an `ant auth login`
profile. Model + label set are module constants so a later swap is one edit.

Cost note: for the full ~100-thread run (hundreds of short replies), prefer the
Batch API (`label_texts_batch`, 50% cheaper, ~1h turnaround) over per-reply
calls.
"""

from pydantic import BaseModel

from src import config

MODEL = "claude-haiku-4-5"

# Ordered to match config.REPLY_TYPE_RULES + fallback. Pydantic field name ->
# canonical label string used everywhere else in the pipeline.
_FIELD_TO_LABEL = {
    "concrete_suggestion": "Concrete Suggestion",
    "explanation": "Explanation",
    "clarification_question": "Clarification Question",
    "encouragement_positive_reaction": "Encouragement / Positive Reaction",
    "off_topic_unclear": "Off-topic / Unclear",
}


class ReplyTypeLabels(BaseModel):
    """One boolean per label — multi-label, every label explicitly decided."""
    concrete_suggestion: bool
    explanation: bool
    clarification_question: bool
    encouragement_positive_reaction: bool
    off_topic_unclear: bool


SYSTEM_PROMPT = """You label replies from the Scratch programming help forum \
(scratch.mit.edu/discuss) — a Q&A forum where mostly young users help each \
other with Scratch projects. You are given a single reply to a help thread.

Assign each of these 5 reply-type labels as true or false. A reply can have \
MORE THAN ONE label (multi-label). Rendered Scratch code is wrapped in \
[Scratch code] ... [/Scratch code] markers.

- concrete_suggestion: proposes a concrete action or fix to try \
("try using...", "you need to...", "use this block", posts a code snippet as a fix).
- explanation: explains a cause, reason, or how something works \
("this happens because...", "the reason is...", "this checks whether...").
- clarification_question: asks the original poster something to understand the \
problem better ("what do you mean?", "can you show your script?", \
"so would X be Y?"). Count it whether or not it ends with a question mark.
- encouragement_positive_reaction: encouragement or a positive/grateful \
reaction WITHOUT giving a concrete solution ("you're close!", "nice try", \
"thanks so much, that helps!", "you're welcome").
- off_topic_unclear: does not fit any label above — off-topic chatter, \
collaboration/recruitment talk, "+1"/"same" noise, or anything unclear.

Rules:
- Set off_topic_unclear = true ONLY when none of the other four apply.
- Judge by meaning, not keywords. A question phrased without "?" is still a \
clarification_question; an "Actually, you need..." correction is an explanation \
(and often a concrete_suggestion too).
- This is independent of emotion/frustration — do not consider tone."""


_client = None


def _get_client():
    """Lazily construct one Anthropic client (reused across calls)."""
    global _client
    if _client is None:
        import anthropic  # imported lazily so the rule-based path needs no SDK
        _client = anthropic.Anthropic()
    return _client


def _labels_from_result(result):
    """Map a ReplyTypeLabels result -> (labels list, evidence dict)."""
    flags = {field: getattr(result, field) for field in _FIELD_TO_LABEL}
    labels = [_FIELD_TO_LABEL[f] for f, on in flags.items() if on]
    if not labels:
        labels = [config.REPLY_TYPE_FALLBACK]
    return labels, {"llm_flags": flags}


def label_reply_type_llm(text):
    """Drop-in for rule-based label_reply_type. Returns (labels, evidence)."""
    client = _get_client()
    response = client.messages.parse(
        model=MODEL,
        max_tokens=256,
        system=[{
            "type": "text",
            "text": SYSTEM_PROMPT,
            "cache_control": {"type": "ephemeral"},  # stable prefix across replies
        }],
        messages=[{"role": "user", "content": f"Reply:\n\n{text}"}],
        output_format=ReplyTypeLabels,
    )
    return _labels_from_result(response.parsed_output)


def label_texts_batch(texts):
    """Cheaper bulk path for the full run via the Batch API (50% off, async).

    Returns a list of label-lists aligned to `texts`. Use for the ~100-thread
    scale run; per-reply `label_reply_type_llm` is fine for the 40-row
    validation.
    """
    import time

    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request

    # structured-output schema for the raw (non-.parse) batch path
    schema = ReplyTypeLabels.model_json_schema()
    schema["additionalProperties"] = False
    output_config = {"format": {"type": "json_schema", "schema": schema}}

    client = _get_client()
    requests = [
        Request(
            custom_id=f"reply-{i}",
            params=MessageCreateParamsNonStreaming(
                model=MODEL,
                max_tokens=256,
                system=[{"type": "text", "text": SYSTEM_PROMPT,
                         "cache_control": {"type": "ephemeral"}}],
                messages=[{"role": "user", "content": f"Reply:\n\n{t}"}],
                output_config=output_config,
            ),
        )
        for i, t in enumerate(texts)
    ]
    batch = client.messages.batches.create(requests=requests)
    while client.messages.batches.retrieve(batch.id).processing_status != "ended":
        time.sleep(30)

    out = [None] * len(texts)
    for result in client.messages.batches.results(batch.id):
        idx = int(result.custom_id.split("-")[1])
        if result.result.type == "succeeded":
            text = next(b.text for b in result.result.message.content
                        if b.type == "text")
            parsed = ReplyTypeLabels.model_validate_json(text)
            out[idx], _ = _labels_from_result(parsed)
        else:
            out[idx] = [config.REPLY_TYPE_FALLBACK]
    return out


if __name__ == "__main__":
    # Re-label the validation sample's replies with Haiku, keeping the gold
    # columns, then score against gold — the same comparison used for the rules.
    import json
    import pandas as pd
    from src.analysis.validation import compute_agreement

    # Credentials come from ANTHROPIC_API_KEY or an `ant auth login` profile;
    # the SDK raises a clear error here if neither is present.
    CSV = "data/validation_sample.csv"
    df = pd.read_csv(CSV, dtype=str).fillna("")
    is_reply = df["is_initial_post"].str.lower().ne("true")
    print(f"Labeling {int(is_reply.sum())} replies with {MODEL} ...")
    for idx, row in df[is_reply].iterrows():
        labels, _ = label_reply_type_llm(row["post"])
        df.at[idx, "auto_reply_types"] = "; ".join(labels)
    df.to_csv(CSV, index=False)
    print(json.dumps(compute_agreement(CSV), indent=2))

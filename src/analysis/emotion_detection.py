"""
Step 3 of the pipeline: EMOTION labeling (binary: Frustration / No Frustration).

Applied to EVERY post (initial post AND replies) per the task spec. The actual
detection lives in src.utils.helpers.detect_frustration so the same logic is
reusable; this module just maps it across the frame.

Frustration signals (see src.config):
  * phrase hits   -> "tried everything", "still doesn't work", "nothing works"
  * repeated punctuation -> "???", "!!!", "?!?!"
  * letter elongation    -> "wooooork", "whyyyy"
  * caps-lock shouting    -> a run of 4+ uppercase letters

Everything else (incl. confusion, gratitude, neutral) is "No Frustration" in
this v1 binary setup, as the spec intends.
"""

from src.utils.helpers import detect_frustration


def label_all_emotions(posts_df):
    """Add `is_frustration` (bool) + `frustration_reason` to a copy of the
    post frame. Runs on initial posts and replies alike."""
    df = posts_df.copy()
    flags = []
    reasons = []
    for text in df["post"]:
        is_frust, why = detect_frustration(text)
        flags.append(is_frust)
        reasons.append(";".join(why))
    df["is_frustration"] = flags
    df["frustration_reason"] = reasons
    return df


if __name__ == "__main__":
    from src.preprocessing.clean_posts import load_structured_posts

    posts = load_structured_posts("data/sample_topics.csv", "data/sample_each_topic.csv")
    labeled = label_all_emotions(posts)
    print("frustration posts:", int(labeled["is_frustration"].sum()), "of", len(labeled))
    print(labeled[labeled["is_frustration"]][["topic_id", "user", "frustration_reason", "post"]]
          .head(15).to_string())

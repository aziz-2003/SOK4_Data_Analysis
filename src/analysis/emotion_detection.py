"""
Step 3 of the pipeline: EMOTION labeling (RQ3, the paper's 4 categories).

Applied to EVERY post (initial post AND replies). Detection lives in
src.utils.helpers.detect_emotions so the same logic stays reusable; this module
maps it across the frame.

Labels (multi-label, see src.config):
  Confusion                       "why", "how do I", "I don't understand",
                                  "what should I do?", general uncertainty
  Frustration                     "tried everything", "still doesn't work",
                                  "nothing works", plus repeated punctuation
                                  ("???", "!!!"), letter elongation and
                                  caps-lock shouting
  Gratitude / Positive Reaction   "thanks", "finally", "yay", "it works now"
  Unclear / Neutral               fallback when nothing fires

`is_frustration` is kept as its own column alongside the label list: RQ2's
correlation tables and the manual gold labels in validation_sample.csv are both
built on it.
"""

from src.utils.helpers import detect_frustration, detect_emotions


def label_all_emotions(posts_df):
    """Add `emotions` (list) + `emotion_reason`, and `is_frustration` (bool) +
    `frustration_reason`, to a copy of the post frame. Runs on initial posts
    and replies alike."""
    df = posts_df.copy()
    emotions = []
    emotion_reasons = []
    flags = []
    reasons = []
    for text in df["post"]:
        labels, why_all = detect_emotions(text)
        emotions.append(labels)
        emotion_reasons.append(str(why_all))
        is_frust, why = detect_frustration(text)
        flags.append(is_frust)
        reasons.append(";".join(why))
    df["emotions"] = emotions
    df["emotion_reason"] = emotion_reasons
    df["is_frustration"] = flags
    df["frustration_reason"] = reasons
    return df


if __name__ == "__main__":
    from src.preprocessing.clean_posts import load_structured_posts

    posts = load_structured_posts("data/sample_topics.csv", "data/sample_each_topic.csv")
    labeled = label_all_emotions(posts)
    print("posts:", len(labeled))
    print("\nemotion label counts:\n",
          labeled.explode("emotions")["emotions"].value_counts())
    print("\nfrustration posts:", int(labeled["is_frustration"].sum()))

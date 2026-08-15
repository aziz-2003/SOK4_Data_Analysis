import re

import pandas as pd

_RE_URL = re.compile(r"https?://\S+|www\.\S+")


def load_structured_posts(
    topics_path="data/topics.csv",
    posts_path="data/each_topic.csv",
):
    topics = pd.read_csv(topics_path)
    posts = pd.read_csv(posts_path)

    topics = _dedup_topics(topics)

    posts = posts[posts["topic_id"].isin(topics["topic_id"])].copy()

    posts = posts.merge(
        topics[["topic_id", "link", "title", "poster", "replies"]],
        on="topic_id",
        how="left",
    )

    posts["post"] = posts["post"].fillna("").astype(str)

    posts["post"] = posts["post"].str.replace(_RE_URL, " ", regex=True)
    posts["post"] = posts["post"].str.replace(r"\s+", " ", regex=True).str.strip()
    posts = posts[posts["post"].str.split().str.len() > 0].copy()

    posts = posts.sort_values(["topic_id", "post_order"]).reset_index(drop=True)

    posts["is_initial_post"] = False
    first_idx = posts.groupby("topic_id").head(1).index
    posts.loc[first_idx, "is_initial_post"] = True
    posts["is_op_post"] = posts["user"] == posts["poster"]

    return posts


def _dedup_topics(topics):
    key = "link" if "link" in topics.columns else None
    if key is None:
        key = ["title", "poster"]
    deduped = topics.drop_duplicates(subset=key, keep="first").reset_index(drop=True)
    return deduped


if __name__ == "__main__":
    df = load_structured_posts()
    print("threads:", df["topic_id"].nunique(), "| posts:", len(df))
    print(df[["topic_id", "user", "post_order", "is_initial_post", "is_op_post"]].head(12))

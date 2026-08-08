"""
Preprocessing: load the scraped tables and produce one tidy post-level frame.

Responsibilities
  - dedup threads (a thread bumped by a new reply can be scraped twice under
    different topic_ids; the topic `link` is the stable identity)
  - attach the thread's OP (`poster`) and reply count to every post
  - flag the initial post per thread (the scraper drops a leading header box,
    so the initial post is the MIN post_order in a thread, not post_order == 0)

Output columns:
  topic_id, link, title, poster, replies (thread reply count),
  user, post, post_order, reply_to, is_initial_post, is_op_post
"""

import pandas as pd


def load_structured_posts(
    topics_path="data/topics.csv",
    posts_path="data/each_topic.csv",
):
    topics = pd.read_csv(topics_path)
    posts = pd.read_csv(posts_path)

    topics = _dedup_topics(topics)

    # keep only posts whose topic survived dedup
    posts = posts[posts["topic_id"].isin(topics["topic_id"])].copy()

    posts = posts.merge(
        topics[["topic_id", "link", "title", "poster", "replies"]],
        on="topic_id",
        how="left",
    )

    posts["post"] = posts["post"].fillna("").astype(str)
    posts = posts.sort_values(["topic_id", "post_order"]).reset_index(drop=True)

    # initial post = smallest post_order within the thread
    first_order = posts.groupby("topic_id")["post_order"].transform("min")
    posts["is_initial_post"] = posts["post_order"] == first_order
    posts["is_op_post"] = posts["user"] == posts["poster"]

    return posts


def _dedup_topics(topics):
    """Collapse duplicate threads to one row, keyed by `link`.

    Falls back to (title, poster) if `link` is missing. Keeps the first-seen
    topic_id so downstream joins stay stable.
    """
    key = "link" if "link" in topics.columns else None
    if key is None:
        key = ["title", "poster"]
    deduped = topics.drop_duplicates(subset=key, keep="first").reset_index(drop=True)
    return deduped


if __name__ == "__main__":
    df = load_structured_posts()
    print("threads:", df["topic_id"].nunique(), "| posts:", len(df))
    print(df[["topic_id", "user", "post_order", "is_initial_post", "is_op_post"]].head(12))

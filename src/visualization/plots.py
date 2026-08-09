"""
Step 5: visualization of the correlation analysis.

Headless (Agg) matplotlib; every function saves a PNG under out_dir
(default data/results/, which is gitignored) and returns its path.
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.analysis import correlation_analysis as ca

OUTCOME_COLORS = {"solved": "#2e7d32", "unsolved": "#c62828", "unclear": "#9e9e9e"}


def _ensure(out_dir):
    os.makedirs(out_dir, exist_ok=True)


def plot_problem_topic_counts(thread_features, out_dir="data/results"):
    """RQ1: how often each problem topic appears."""
    _ensure(out_dir)
    df = ca.problem_topic_summary(thread_features).set_index("problem_topic")
    ax = df["n_threads"].sort_values().plot(kind="barh", figsize=(9, 6),
                                            color="#1565c0")
    ax.set_title("Problem topics by number of threads")
    ax.set_xlabel("threads (multi-label: a thread can carry several topics)")
    ax.set_ylabel("problem topic")
    plt.tight_layout()
    path = f"{out_dir}/problem_topic_counts.png"
    plt.savefig(path, dpi=120)
    plt.close()
    return path


def plot_problem_topic_solved_rate(thread_features, out_dir="data/results"):
    """RQ1: outcome split within each problem topic."""
    _ensure(out_dir)
    df = ca.problem_topic_summary(thread_features).set_index("problem_topic")
    df = df.sort_values("solved_rate")
    cols = [f"{o}_rate" for o in ca.OUTCOMES]
    ax = df[cols].plot(kind="barh", stacked=True, figsize=(10, 6),
                       color=[OUTCOME_COLORS[o] for o in ca.OUTCOMES])
    ax.set_title("Outcome distribution within each problem topic")
    ax.set_xlabel("share of threads")
    ax.set_ylabel("problem topic")
    ax.legend(ca.OUTCOMES, title="outcome", bbox_to_anchor=(1.01, 1), loc="upper left")
    plt.tight_layout()
    path = f"{out_dir}/problem_topic_solved_rate.png"
    plt.savefig(path, dpi=120)
    plt.close()
    return path


def plot_problem_topic_replies(thread_features, out_dir="data/results"):
    """RQ1: which problem topics attract the most discussion."""
    _ensure(out_dir)
    df = ca.problem_topic_summary(thread_features).set_index("problem_topic")
    df = df.sort_values("mean_replies")
    ax = df["mean_replies"].plot(kind="barh", figsize=(9, 6), color="#6a1b9a")
    ax.set_title("Mean replies per thread by problem topic")
    ax.set_xlabel("mean number of replies")
    ax.set_ylabel("problem topic")
    plt.tight_layout()
    path = f"{out_dir}/problem_topic_replies.png"
    plt.savefig(path, dpi=120)
    plt.close()
    return path


def plot_reply_type_by_outcome(thread_features, out_dir="data/results"):
    _ensure(out_dir)
    data = ca.reply_type_by_outcome(thread_features, normalize=True)  # rows=type, cols=outcome
    ax = data.plot(kind="bar", figsize=(10, 6),
                   color=[OUTCOME_COLORS.get(o, "#607d8b") for o in data.columns])
    ax.set_title("Reply-type composition by thread outcome (column-normalized)")
    ax.set_ylabel("share of replies within outcome")
    ax.set_xlabel("reply type")
    plt.xticks(rotation=30, ha="right")
    plt.legend(title="outcome")
    plt.tight_layout()
    path = f"{out_dir}/reply_type_by_outcome.png"
    plt.savefig(path, dpi=120)
    plt.close()
    return path


def plot_reply_type_solved_rate(thread_features, out_dir="data/results"):
    _ensure(out_dir)
    df = ca.reply_type_solved_rate(thread_features).set_index("reply_type")
    cols = [f"{o}_rate" for o in ca.OUTCOMES]
    ax = df[cols].plot(kind="barh", stacked=True, figsize=(10, 6),
                       color=[OUTCOME_COLORS[o] for o in ca.OUTCOMES])
    ax.set_title("Outcome distribution among threads containing each reply-type")
    ax.set_xlabel("share of threads")
    ax.legend(ca.OUTCOMES, title="outcome", bbox_to_anchor=(1.01, 1), loc="upper left")
    plt.tight_layout()
    path = f"{out_dir}/reply_type_solved_rate.png"
    plt.savefig(path, dpi=120)
    plt.close()
    return path


def plot_emotion_by_outcome(thread_features, out_dir="data/results"):
    """RQ3: share of threads in each outcome showing each emotion."""
    _ensure(out_dir)
    df = ca.emotion_presence_by_outcome(thread_features).set_index("emotion")
    cols = [o for o in ca.OUTCOMES if o in df.columns]
    ax = df[cols].plot(kind="bar", figsize=(9, 5),
                       color=[OUTCOME_COLORS[o] for o in cols])
    ax.set_title("Emotional expressions by thread outcome")
    ax.set_ylabel("share of threads showing the emotion")
    ax.set_xlabel("emotion")
    plt.xticks(rotation=20, ha="right")
    plt.legend(title="outcome")
    plt.tight_layout()
    path = f"{out_dir}/emotion_by_outcome.png"
    plt.savefig(path, dpi=120)
    plt.close()
    return path


def plot_frustration_by_outcome(thread_features, out_dir="data/results"):
    _ensure(out_dir)
    data = ca.frustration_by_outcome(thread_features, normalize=True)
    ax = data.T.plot(kind="bar", figsize=(8, 5),
                     color=["#90a4ae", "#e64a19"])
    ax.set_title("Frustration presence by thread outcome")
    ax.set_ylabel("share of threads")
    ax.set_xlabel("outcome")
    plt.xticks(rotation=0)
    plt.legend(["No Frustration", "Frustration"], title="thread contains")
    plt.tight_layout()
    path = f"{out_dir}/frustration_by_outcome.png"
    plt.savefig(path, dpi=120)
    plt.close()
    return path


def plot_replies_by_outcome(thread_features, out_dir="data/results"):
    _ensure(out_dir)
    data = ca.replies_by_outcome(thread_features)
    ax = data["mean"].plot(kind="bar", figsize=(7, 5),
                           color=[OUTCOME_COLORS.get(o, "#607d8b") for o in data.index])
    ax.set_title("Mean replies per thread by outcome")
    ax.set_ylabel("mean number of replies")
    ax.set_xlabel("outcome")
    plt.xticks(rotation=0)
    plt.tight_layout()
    path = f"{out_dir}/replies_by_outcome.png"
    plt.savefig(path, dpi=120)
    plt.close()
    return path


def plot_all(thread_features, out_dir="data/results"):
    return [
        plot_problem_topic_counts(thread_features, out_dir),
        plot_problem_topic_solved_rate(thread_features, out_dir),
        plot_problem_topic_replies(thread_features, out_dir),
        plot_reply_type_by_outcome(thread_features, out_dir),
        plot_reply_type_solved_rate(thread_features, out_dir),
        plot_emotion_by_outcome(thread_features, out_dir),
        plot_frustration_by_outcome(thread_features, out_dir),
        plot_replies_by_outcome(thread_features, out_dir),
    ]


if __name__ == "__main__":
    from src.analysis.pipeline import run

    _, tf = run("data/sample_topics.csv", "data/sample_each_topic.csv")
    for p in plot_all(tf):
        print("wrote", p)

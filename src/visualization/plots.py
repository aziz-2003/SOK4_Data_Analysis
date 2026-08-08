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
        plot_reply_type_by_outcome(thread_features, out_dir),
        plot_reply_type_solved_rate(thread_features, out_dir),
        plot_frustration_by_outcome(thread_features, out_dir),
        plot_replies_by_outcome(thread_features, out_dir),
    ]


if __name__ == "__main__":
    from src.analysis.pipeline import run

    _, tf = run("data/sample_topics.csv", "data/sample_each_topic.csv")
    for p in plot_all(tf):
        print("wrote", p)

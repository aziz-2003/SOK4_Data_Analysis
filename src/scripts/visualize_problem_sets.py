"""
One-off runner: generates the requested problem-set visualizations on the
10-topic sample corpus (data/sample_topics.csv / sample_each_topic.csv),
saved to out/ (not data/results/, so this doesn't collide with the normal
`analyze` output):

  1. plot_cluster_counts                    threads per problem set
  2. plot_cluster_solved_rate                solved rate per problem set
  3. plot_cluster_solved_rate_vs_replies     solved rate vs engagement (replies)
  4. plot_cluster_reply_type_sums            sum of each reply type per problem set
  5. plot_reply_type_solved_rate             which reply type goes with a higher
                                             solved rate overall (companion to #4)
  6. plot_cluster_emotion_rates              which problem set produces the most
                                             frustration/confusion/happiness

config.PROBLEM_CLUSTER_MIN_THREADS/K are lowered here (not in config.py) —
the real thresholds are tuned for the ~100-thread corpus; at 10 threads the
default min-threads gate would skip clustering entirely and every chart
would show a single "insufficient data" bucket. This is a one-off process
override, not a permanent config change.

Needs GROQ_API_KEY in the environment (outcome/reply-type/emotion/cluster
labeling all call Groq). Run: python -m src.scripts.visualize_problem_sets
"""

from src import config

config.PROBLEM_CLUSTER_MIN_THREADS = 3
config.PROBLEM_CLUSTER_K = 3

from src.analysis.pipeline import run  # noqa: E402  (must follow the config override above)
from src.visualization import plots  # noqa: E402

OUT_DIR = "out"

if __name__ == "__main__":
    posts_labeled, thread_features = run(
        "data/sample_topics.csv", "data/sample_each_topic.csv"
    )
    print(f"threads: {len(thread_features)} | posts: {len(posts_labeled)}")

    paths = [
        plots.plot_cluster_counts(thread_features, out_dir=OUT_DIR),
        plots.plot_cluster_solved_rate(thread_features, out_dir=OUT_DIR),
        plots.plot_cluster_solved_rate_vs_replies(thread_features, out_dir=OUT_DIR),
        plots.plot_cluster_reply_type_sums(thread_features, out_dir=OUT_DIR),
        plots.plot_reply_type_solved_rate(thread_features, out_dir=OUT_DIR),
        plots.plot_cluster_emotion_rates(thread_features, out_dir=OUT_DIR),
    ]
    print("\nwrote:")
    for p in paths:
        if p:
            print(" ", p)

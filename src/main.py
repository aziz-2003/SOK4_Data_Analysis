"""
SO4K entry point.

Three commands, selectable from the CLI:

  scrape           collect topics + posts from the Scratch forum -> data/*.csv
  analyze          run the labeling pipeline (reply-type -> outcome -> emotion
                   -> problem clustering), write labeled_posts.csv /
                   thread_features.csv, print the correlation tables, save
                   figures and a manual-validation sample. Reply-type,
                   outcome, and emotion are all LLM-classified (Groq, free
                   tier) by default — needs GROQ_API_KEY in the environment.
  cluster-inspect  human-run tool to pick PROBLEM_CLUSTER_K: sweeps candidate
                   k values, prints silhouette + cluster sizes + representative
                   discussions, and refreshes data/cluster_labels.csv for
                   hand-labeling. Not part of `analyze` (analyze always uses
                   the fixed config.PROBLEM_CLUSTER_K, non-interactively).

Examples:
  GROQ_API_KEY=... python -m src.main analyze         # full data/ csvs
  GROQ_API_KEY=... python -m src.main analyze --sample
  python -m src.main scrape --max-topics 100          # full collection
  python -m src.main scrape --max-topics 8 --sample   # small batch
  python -m src.main cluster-inspect                  # pick k, refresh cluster labels
"""

import argparse

from src.data_collection import each_topic_scraper, topics_scraper


def _paths(use_sample):
    if use_sample:
        return "data/sample_topics.csv", "data/sample_each_topic.csv"
    return "data/topics.csv", "data/each_topic.csv"


def scrape(max_topics, use_sample):
    topics_path, posts_path = _paths(use_sample)
    topics_scraper.scrape_topics(max_topics=max_topics, out_path=topics_path)
    each_topic_scraper.scrape_each_topic(topics_path=topics_path, out_path=posts_path)


def analyze(use_sample):
    # imported lazily so `scrape` doesn't require the analysis stack
    from src.analysis import correlation_analysis as ca
    from src.analysis.emotion_detection import label_all_emotions
    from src.analysis.outcome_labeling import label_all_outcomes
    from src.analysis.pipeline import run_and_save
    from src.analysis.validation import compute_agreement, export_validation_sample
    from src.visualization.plots import plot_all

    topics_path, posts_path = _paths(use_sample)
    posts_labeled, thread_features = run_and_save(topics_path, posts_path)

    print(f"threads: {len(thread_features)} | posts: {len(posts_labeled)}\n")
    for name, frame in ca.summary(thread_features).items():
        print(f"===== {name} =====")
        print(frame, "\n")

    figs = plot_all(thread_features)
    # recomputed (cache-backed, so cheap) rather than threaded through
    # run_and_save, matching the existing pattern for outcomes below
    outcomes = label_all_outcomes(posts_labeled)
    emotions = label_all_emotions(posts_labeled, outcomes)
    sample_path = export_validation_sample(posts_labeled, outcomes, emotions)

    # LLM-vs-manual agreement, printed as part of every run: §3.4 names this as
    # the mitigation for our labelers being wrong, so it belongs in the output
    # rather than in a module __main__ nobody calls.
    agreement = compute_agreement(sample_path)
    if agreement:
        print("\n===== agreement vs manual gold labels =====")
        for task, scores in agreement.items():
            print(f"  {task}: {scores}")

    print("\nfigures:", figs)
    print("validation sample:", sample_path)


def cluster_inspect(use_sample):
    """Human-run tool to pick config.PROBLEM_CLUSTER_K: sweeps candidate k
    values, prints silhouette + cluster sizes + representative discussions
    for the currently-configured k, and refreshes data/cluster_labels.csv for
    hand-labeling. Not part of `analyze` — CLAUDE.md forbids picking k by
    argmax(silhouette) alone, so this is a report a human reads, not a
    decision the pipeline makes automatically.
    """
    from pathlib import Path

    from sklearn.cluster import KMeans

    from src import config
    from src.analysis.problem_clustering import (
        EmbeddingUnavailableError,
        build_clustering_corpus,
        cluster_signature,
        embed_texts,
        representative_discussions,
        sweep_k,
        write_cluster_label_sheet,
    )
    from src.preprocessing.clean_posts import load_structured_posts

    topics_path, posts_path = _paths(use_sample)
    posts = load_structured_posts(topics_path, posts_path)
    corpus = build_clustering_corpus(posts)
    print(f"corpus: {len(corpus)} threads with an initial post")

    if len(corpus) < 3:
        print("too few threads to cluster (need at least 3) — scrape more data first.")
        return

    try:
        embeddings = embed_texts(corpus["clustering_text"].tolist())
    except EmbeddingUnavailableError as exc:
        print(f"embedding model unavailable: {exc}")
        print("check your internet connection (first run needs to download the "
              "model) and try again.")
        return

    report = sweep_k(embeddings, config.PROBLEM_CLUSTER_K_RANGE)
    lines = ["k | silhouette | cluster_sizes", "-" * 40]
    for _, row in report.iterrows():
        lines.append(f"{row['k']:>2} | {row['silhouette']:>10} | {row['cluster_sizes']}")
    report_text = "\n".join(lines)
    print(report_text)
    if len(corpus) < 50:
        print("\nnote: silhouette scores are noisy on this few threads — read "
              "the representative discussions below, don't just trust the number.")

    k = min(max(config.PROBLEM_CLUSTER_K, 2), len(corpus) - 1)
    model = KMeans(n_clusters=k, random_state=config.PROBLEM_CLUSTER_RANDOM_STATE,
                   n_init="auto")
    labels = model.fit_predict(embeddings)
    reps = representative_discussions(
        corpus["topic_id"], corpus["title"], corpus["clustering_text"],
        embeddings, labels, model.cluster_centers_,
    )
    print(f"\n===== representative discussions at k={k} "
          f"(current config.PROBLEM_CLUSTER_K) =====")
    for _, row in reps.iterrows():
        print(f"\ncluster {row['cluster_id']} (size {row['cluster_size']}):")
        for title in row["representative_titles"]:
            print(f"  - {title}")

    Path("data/results").mkdir(parents=True, exist_ok=True)
    Path("data/results/cluster_k_report.txt").write_text(report_text + "\n", encoding="utf-8")

    sig = cluster_signature(corpus["topic_id"], k, config.EMBEDDING_MODEL_NAME)
    write_cluster_label_sheet(reps, sig)
    print("\nedit data/cluster_labels.csv's problem_label column, then run "
          "`python -m src.main analyze` to pick the labels up. To change k, "
          "edit config.PROBLEM_CLUSTER_K and re-run this command.")


def main():
    parser = argparse.ArgumentParser(description="SO4K discussion analysis")
    sub = parser.add_subparsers(dest="command", required=True)

    p_scrape = sub.add_parser("scrape", help="collect data from the Scratch forum")
    p_scrape.add_argument("--max-topics", type=int, default=100)
    p_scrape.add_argument("--sample", action="store_true",
                          help="write to data/sample_*.csv instead of data/*.csv")

    p_analyze = sub.add_parser("analyze", help="run the labeling + analysis pipeline "
                                                "(needs GROQ_API_KEY)")
    p_analyze.add_argument("--sample", action="store_true",
                           help="use data/sample_*.csv")

    p_cluster = sub.add_parser("cluster-inspect",
                               help="pick PROBLEM_CLUSTER_K and refresh data/cluster_labels.csv")
    p_cluster.add_argument("--sample", action="store_true",
                           help="use data/sample_*.csv")

    args = parser.parse_args()
    if args.command == "scrape":
        scrape(args.max_topics, args.sample)
    elif args.command == "analyze":
        analyze(args.sample)
    elif args.command == "cluster-inspect":
        cluster_inspect(args.sample)


if __name__ == "__main__":
    main()

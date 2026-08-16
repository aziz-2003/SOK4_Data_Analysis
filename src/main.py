import argparse

from src.data_collection import each_topic_scraper, topics_scraper


def _paths(use_sample):
    if use_sample:
        return "data/sample_topics.csv", "data/sample_each_topic.csv"
    return "data/topics.csv", "data/each_topic.csv"


def _stage(number, total, description):
    print(f"\n{'=' * 70}")
    print(f"[{number}/{total}] {description}")
    print(f"{'=' * 70}\n", flush=True)


def _require_groq_key():
    import os

    if not os.environ.get("GROQ_API_KEY"):
        raise SystemExit(
            "GROQ_API_KEY is not set. The labeling steps run on an LLM (Groq) — "
            "get a free key at console.groq.com and run e.g. "
            "`GROQ_API_KEY=... python -m src.main all`.\n"
            "Stopping now so you do not scrape for several minutes and only "
            "then hit this error."
        )


def scrape(max_topics, use_sample, min_replies):
    topics_path, posts_path = _paths(use_sample)
    topics_scraper.scrape_topics(max_topics=max_topics, out_path=topics_path, min_replies=min_replies)
    each_topic_scraper.scrape_each_topic(topics_path=topics_path, out_path=posts_path)


def analyze(use_sample):
    from src.analysis import correlation_analysis as ca
    from src.analysis.emotion_detection import label_all_emotions
    from src.analysis.outcome_labeling import label_all_outcomes
    from src.analysis.pipeline import run_and_save
    from src.analysis.problem_topic_llm import label_all_problem_topics
    from src.analysis.validation import compute_agreement, export_validation_sample
    from src.visualization.plots import plot_all

    topics_path, posts_path = _paths(use_sample)
    posts_labeled, thread_features = run_and_save(topics_path, posts_path)

    print(f"threads: {len(thread_features)} | posts: {len(posts_labeled)}\n")
    for name, frame in ca.summary(thread_features).items():
        print(f"===== {name} =====")
        print(frame, "\n")

    figs = plot_all(thread_features)

    outcomes = label_all_outcomes(posts_labeled)
    emotions = label_all_emotions(posts_labeled, outcomes)
    problem_topics = label_all_problem_topics(posts_labeled)
    sample_path = export_validation_sample(posts_labeled, outcomes, emotions,
                                           problem_topics)

    agreement = compute_agreement(sample_path)
    if agreement:
        print("\n===== agreement vs manual gold labels =====")
        for task, scores in agreement.items():
            print(f"  {task}: {scores}")

    print("\nfigures:", figs)
    print("validation sample:", sample_path)


def cluster_inspect(use_sample):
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
    print("\nthis command is exploratory only — `analyze` does NOT read "
          "data/cluster_labels.csv. Problem labels come from the LLM "
          "classifier in src/analysis/problem_topic_llm.py, so no manual "
          "labeling is needed. Use the clusters above to check whether the "
          "taxonomy in config.PROBLEM_TOPIC_RULES is missing a category. To "
          "change k, edit config.PROBLEM_CLUSTER_K and re-run.")


def run_all(max_topics, use_sample, min_replies, skip_scrape):
    from src.analysis.problem_topic_llm import label_all_problem_topics
    from src.preprocessing.clean_posts import load_structured_posts

    _require_groq_key()
    topics_path, posts_path = _paths(use_sample)

    if skip_scrape:
        print(f"--skip-scrape: reusing {topics_path} and {posts_path}")
    else:
        _stage(1, 4, f"scraping up to {max_topics} topics "
                     f"(at least {min_replies} replies each)")
        topics_scraper.scrape_topics(max_topics=max_topics, out_path=topics_path,
                                     min_replies=min_replies)

        _stage(2, 4, "scraping every post of each topic")
        each_topic_scraper.scrape_each_topic(topics_path=topics_path,
                                             out_path=posts_path)

    _stage(3, 4, "labeling each thread's problem with the LLM")
    posts = load_structured_posts(topics_path, posts_path)
    problem_topics = label_all_problem_topics(posts)
    print(f"labeled {len(problem_topics)} threads")
    print("\nprimary problem topics:")
    print(problem_topics["primary_problem_topic"].value_counts().to_string())

    _stage(4, 4, "outcome, reply-type and emotion labeling + analysis")
    analyze(use_sample)


def main():
    parser = argparse.ArgumentParser(description="SO4K discussion analysis")
    sub = parser.add_subparsers(dest="command", required=True)

    p_scrape = sub.add_parser("scrape", help="collect data from the Scratch forum")
    p_scrape.add_argument("--max-topics", type=int, default=100)
    p_scrape.add_argument("--min-replies", type=int, default=1,
                          help="only keep topics with at least this many replies")
    p_scrape.add_argument("--sample", action="store_true",
                          help="write to data/sample_*.csv instead of data/*.csv")

    p_analyze = sub.add_parser("analyze", help="run the labeling + analysis pipeline "
                                                "(needs GROQ_API_KEY)")
    p_analyze.add_argument("--sample", action="store_true",
                           help="use data/sample_*.csv")

    p_cluster = sub.add_parser("cluster-inspect",
                               help="exploratory clustering only — does not feed `analyze`")
    p_cluster.add_argument("--sample", action="store_true",
                           help="use data/sample_*.csv")

    p_all = sub.add_parser("all", help="scrape, label with the LLM, then analyze "
                                       "(needs GROQ_API_KEY)")
    p_all.add_argument("--max-topics", type=int, default=300)
    p_all.add_argument("--min-replies", type=int, default=2,
                       help="only keep topics with at least this many replies")
    p_all.add_argument("--skip-scrape", action="store_true",
                       help="reuse the existing CSVs instead of scraping again")
    p_all.add_argument("--sample", action="store_true",
                       help="use data/sample_*.csv")

    args = parser.parse_args()
    if args.command == "scrape":
        scrape(args.max_topics, args.sample, args.min_replies)
    elif args.command == "analyze":
        analyze(args.sample)
    elif args.command == "cluster-inspect":
        cluster_inspect(args.sample)
    elif args.command == "all":
        run_all(args.max_topics, args.sample, args.min_replies, args.skip_scrape)


if __name__ == "__main__":
    main()

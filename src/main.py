"""
SO4K entry point.

Two stages, selectable from the CLI:

  scrape    collect topics + posts from the Scratch forum -> data/*.csv
  analyze   run the labeling pipeline (outcome -> reply-type -> emotion),
            write labeled_posts.csv / thread_features.csv, print the
            correlation tables, save figures and a manual-validation sample

Examples:
  python -m src.main analyze                        # full data/ csvs
  python -m src.main analyze --sample               # the small validation batch
  python -m src.main scrape --max-topics 100        # full collection
  python -m src.main scrape --max-topics 8 --sample # small batch
"""

import argparse

from src.data_collection import topics_scraper, each_topic_scraper


def _paths(use_sample):
    if use_sample:
        return "data/sample_topics.csv", "data/sample_each_topic.csv"
    return "data/topics.csv", "data/each_topic.csv"


def scrape(max_topics, use_sample):
    topics_path, posts_path = _paths(use_sample)
    topics_scraper.scrape_topics(max_topics=max_topics, out_path=topics_path)
    each_topic_scraper.scrape_each_topic(topics_path=topics_path, out_path=posts_path)


def analyze(use_sample, reply_labeler_name="rules"):
    # imported lazily so `scrape` doesn't require the analysis stack
    from src.analysis.pipeline import run_and_save
    from src.analysis import correlation_analysis as ca
    from src.analysis.outcome_labeling import label_all_outcomes
    from src.analysis.validation import export_validation_sample, compute_agreement
    from src.visualization.plots import plot_all

    reply_labeler = None  # rule-based default
    if reply_labeler_name == "llm":
        from src.analysis.reply_type_llm import label_reply_type_llm
        reply_labeler = label_reply_type_llm
        print("reply-type: Claude Haiku 4.5 (outcome + frustration stay rule-based)\n")

    topics_path, posts_path = _paths(use_sample)
    posts_labeled, thread_features = run_and_save(topics_path, posts_path,
                                                  reply_labeler=reply_labeler)

    print(f"threads: {len(thread_features)} | posts: {len(posts_labeled)}\n")
    for name, frame in ca.summary(thread_features).items():
        print(f"===== {name} =====")
        print(frame, "\n")

    figs = plot_all(thread_features)
    outcomes = label_all_outcomes(posts_labeled)
    sample_path = export_validation_sample(posts_labeled, outcomes)

    # Rule-vs-manual agreement, printed as part of every run: §3.4 names this as
    # the mitigation for our rules being wrong, so it belongs in the output
    # rather than in a module __main__ nobody calls.
    agreement = compute_agreement(sample_path)
    if agreement:
        print("\n===== agreement vs manual gold labels =====")
        for task, scores in agreement.items():
            print(f"  {task}: {scores}")

    print("\nfigures:", figs)
    print("validation sample:", sample_path)


def main():
    parser = argparse.ArgumentParser(description="SO4K discussion analysis")
    sub = parser.add_subparsers(dest="command", required=True)

    p_scrape = sub.add_parser("scrape", help="collect data from the Scratch forum")
    p_scrape.add_argument("--max-topics", type=int, default=100)
    p_scrape.add_argument("--sample", action="store_true",
                          help="write to data/sample_*.csv instead of data/*.csv")

    p_analyze = sub.add_parser("analyze", help="run the labeling + analysis pipeline")
    p_analyze.add_argument("--sample", action="store_true",
                           help="use data/sample_*.csv")
    p_analyze.add_argument("--reply-labeler", choices=["rules", "llm"],
                           default="rules",
                           help="reply-type labeler: rules (default) or llm "
                                "(Claude Haiku 4.5; needs ANTHROPIC_API_KEY)")

    args = parser.parse_args()
    if args.command == "scrape":
        scrape(args.max_topics, args.sample)
    elif args.command == "analyze":
        analyze(args.sample, args.reply_labeler)


if __name__ == "__main__":
    main()

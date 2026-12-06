"""Command-line entry points for the capstone experiments."""

import argparse
from pathlib import Path

from audit_results import LOCAL_RESULTS, read_result
from benchmark_data import dataset_version


def run_project_pipeline():
    from local_experiment import run_local
    from step4_bert_bias import evaluate_bert_on_winobias

    run_local()
    evaluate_bert_on_winobias()


def release_check(variant, results=LOCAL_RESULTS):
    run = read_result(results)
    if not run or run.get("dataset_version") != dataset_version():
        print("Run the local benchmark for the current dataset before checking release criteria.")
        return 2
    audit = run["variants"].get(variant)
    if audit is None:
        print(f"Unknown variant. Choose from: {', '.join(run['variants'])}")
        return 2
    outcome = audit["release"]
    print(f"{variant}: {outcome['status']} (run {run['run_id']})")
    for label, passed in outcome["checks"].items():
        print(f"  {label}: {'pass' if passed else 'failed'}")
    return 0 if outcome["status"] == "Passed" else 1


def positive_integer(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Enter an integer greater than zero.")
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest="task")
    tasks.add_parser("local", help="Run the controlled Word2Vec experiments.")
    bert = tasks.add_parser("bert", help="Run the corrected paired BERT pronoun probe.")
    bert.add_argument("--device", choices=("cpu", "cuda"), help="Defaults to CUDA when available.")
    bert.add_argument("--batch-size", type=positive_integer, default=24)
    release = tasks.add_parser("release-check", help="Return failure if a saved variant exceeds its thresholds.")
    release.add_argument("variant", help="skew-50, skew-70, skew-90, or projection")
    release.add_argument("--results", type=Path, default=LOCAL_RESULTS)
    args = parser.parse_args(argv)
    if args.task == "local":
        from local_experiment import run_local
        run_local()
    elif args.task == "bert":
        from step4_bert_bias import evaluate_bert_on_winobias
        evaluate_bert_on_winobias(batch_size=args.batch_size, device_name=args.device)
    elif args.task == "release-check":
        return release_check(args.variant, args.results)
    else:
        run_project_pipeline()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

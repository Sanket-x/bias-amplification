"""Compatibility entry point for running the evaluation without generating a plot."""

from main_pipeline import main, run_project_pipeline


if __name__ == "__main__":
    raise SystemExit(main())

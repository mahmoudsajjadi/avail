"""Build an AVAIL Card from a CSV of participant-held-out probabilities."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from .card import AVAILCard
from .lift import from_predictions

REQUIRED_COLUMNS = ("subject_id", "label", "p_wrist", "p_wrist_model")
REFERENCE_COLUMNS = ("p_reference", "p_reference_model")


def main(argv: Sequence[str] | None = None) -> int:
    """Read a prediction CSV and write a Markdown card.

    Parameters
    ----------
    argv:
        CLI arguments. Defaults to the process arguments.

    Returns
    -------
    int
        Exit status 0 on success. Invalid arguments or data exit with status 2.

    Examples
    --------
    Run "avail-card predictions.csv --out card.md --metric brier" to report Brier
    score differences. The CSV schema is shown by "avail-card --help".
    """
    parser = argparse.ArgumentParser(
        prog="avail-card",
        description="Write an AVAIL Card from aligned, participant-held-out probabilities of label 1.",
        epilog="Required CSV columns: " + ", ".join(REQUIRED_COLUMNS) +
        ". Optional reference pair: " + ", ".join(REFERENCE_COLUMNS) + ".",
    )
    parser.add_argument("predictions", type=Path, help="CSV with one row per recording window")
    parser.add_argument("--out", required=True, type=Path, help="path for the Markdown card")
    parser.add_argument("--model", default="Model", help="model name on the card")
    parser.add_argument("--dataset", help="dataset name on the card (default: input filename stem)")
    parser.add_argument("--task", default="Label 1 versus label 0", help="condition comparison on the card")
    parser.add_argument("--metric", choices=("logloss", "brier"), default="logloss", help="loss used for paired lift")
    args = parser.parse_args(argv)

    try:
        if args.predictions.resolve() == args.out.resolve():
            parser.error("--out must differ from the input CSV")
        data = pd.read_csv(args.predictions, dtype={"subject_id": "string"}, keep_default_na=False)
        missing = [name for name in REQUIRED_COLUMNS if name not in data.columns]
        if missing:
            parser.error("missing required CSV columns: " + ", ".join(missing))

        lift = from_predictions(
            data["label"], data["subject_id"], data["p_wrist"], data["p_wrist_model"],
            reference=data.get("p_reference"), reference_plus_model=data.get("p_reference_model"),
            metric=args.metric,
        )
        card = AVAILCard(
            args.model, args.dataset or args.predictions.stem, args.task, lift,
            notes={"Prediction source": "Supplied probabilities from participant-held-out evaluation",
                   "Analysis sample": "Paired lift uses participants with both labels. Pooled AUROC uses all input rows."},
        )
        card.to_markdown(args.out)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

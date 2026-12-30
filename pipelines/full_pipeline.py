"""Train, backtest and walk forward on a single snapshot."""

from pipelines.backtest_pipeline import backtest
from pipelines.settings import input_args
from pipelines.train_pipeline import train
from pipelines.walk_forward import run_folds


def main() -> None:
    args = input_args("Train, backtest and walk forward on one AAPL sample")
    bundle, data = train(args.end, args.snapshot)
    backtest(bundle, data)
    run_folds(data, bundle["sha256"])


if __name__ == "__main__":
    main()

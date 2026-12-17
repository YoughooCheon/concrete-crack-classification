import argparse

from src.config import EPOCHS
from src.data import get_dls
from src.model import get_learner


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="development only: use N images")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    args = ap.parse_args()

    dls = get_dls(limit=args.limit)
    learn = get_learner(dls)
    learn.fine_tune(args.epochs)


if __name__ == "__main__":
    main()
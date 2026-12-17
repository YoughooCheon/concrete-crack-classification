import argparse

from fastai.vision.all import CSVLogger

from src.config import EPOCHS, MODEL_PATH, RESULTS_DIR
from src.data import get_dls
from src.model import get_learner


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="development only: use N images")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--lr", type=float, default=2e-3, help="base learning rate (see find_lr output)")
    args = ap.parse_args()

    dls = get_dls(limit=args.limit)
    learn = get_learner(dls)

    history = RESULTS_DIR / "history.csv"
    history.unlink(missing_ok=True)
    learn.fine_tune(args.epochs, base_lr=args.lr,
                    cbs=CSVLogger(fname=history, append=True))

    learn.export(MODEL_PATH)
    print("saved model:", MODEL_PATH)
    print("saved history:", history)


if __name__ == "__main__":
    main()
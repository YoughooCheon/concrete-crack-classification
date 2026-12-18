import json

import pandas as pd
from fastai.vision.all import load_learner
from sklearn.metrics import classification_report

from src.config import MODEL_PATH, RESULTS_DIR
from src.external_data import ext_label, get_external_files


def main():
    files, n, found = get_external_files()
    print("found:", found, "-> using", n, "per class")

    learn = load_learner(MODEL_PATH)
    vocab = list(learn.dls.vocab)
    probs, _ = learn.get_preds(dl=learn.dls.test_dl(files))

    y_pred = [vocab[int(i)] for i in probs.argmax(dim=1)]
    y_true = [ext_label(f) for f in files]
    p_crack = probs[:, vocab.index("Positive")].tolist()

    text = classification_report(y_true, y_pred, digits=4)
    print(text)
    (RESULTS_DIR / "external_metrics.txt").write_text(text)
    as_dict = classification_report(y_true, y_pred, output_dict=True)
    (RESULTS_DIR / "external_metrics.json").write_text(json.dumps(as_dict, indent=2))

    pd.DataFrame({
        "path": [str(f) for f in files],
        "y_true": y_true, "y_pred": y_pred, "p_crack": p_crack,
    }).to_csv(RESULTS_DIR / "external_predictions.csv", index=False)
    print("saved external_metrics.* and external_predictions.csv")


if __name__ == "__main__":
    main()
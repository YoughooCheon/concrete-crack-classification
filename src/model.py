from fastai.vision.all import F1Score, Precision, Recall, accuracy, resnet18, vision_learner

from src.data import get_dls


def get_learner(dls, arch=resnet18):
    metrics = [accuracy, Precision(), Recall(), F1Score()]
    return vision_learner(dls, arch, metrics=metrics)


if __name__ == "__main__":
    learn = get_learner(get_dls(limit=500))
    n_params = sum(p.numel() for p in learn.model.parameters())
    print("parameters:", n_params)
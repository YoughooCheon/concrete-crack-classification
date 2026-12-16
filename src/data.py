import random

from fastai.vision.all import (
    CategoryBlock, DataBlock, ImageBlock, RandomSplitter, Resize,
    aug_transforms, get_image_files, parent_label,
)

from src.config import (
    BATCH_SIZE, DATA_DIR, IMG_SIZE, NUM_WORKERS, SEED, VALID_PCT,
)


def get_dls(limit=None, bs=BATCH_SIZE):
    files = sorted(get_image_files(DATA_DIR))
    if limit:
        files = random.Random(SEED).sample(files, limit)
    dblock = DataBlock(
        blocks=(ImageBlock, CategoryBlock),
        get_y=parent_label,
        splitter=RandomSplitter(VALID_PCT, seed=SEED),
        item_tfms=Resize(IMG_SIZE),
        batch_tfms=aug_transforms(
            do_flip=True, flip_vert=True, max_rotate=15.0,
            max_zoom=1.1, max_lighting=0.2, max_warp=0.0,
        ),
    )
    return dblock.dataloaders(files, bs=bs, num_workers=NUM_WORKERS)


if __name__ == "__main__":
    dls = get_dls(limit=500)
    print("classes:", dls.vocab)
    print("train:", len(dls.train_ds), "valid:", len(dls.valid_ds))
    xb, yb = dls.one_batch()
    print("batch:", xb.shape, yb[:8])
"""Train a MobileNetV2 classifier on data/rice/ and save the model and labels."""

import json
from pathlib import Path

import tensorflow as tf

from tools import IMAGE_SIZE, preprocess_image

DATA_DIR = Path("data/rice")
MODEL_DIR = Path("model")
MODEL_PATH = MODEL_DIR / "rice_model.keras"
LABELS_PATH = MODEL_DIR / "labels.json"

BATCH_SIZE = 32
INITIAL_EPOCHS = 8
FINE_TUNE_EPOCHS = 3
FINE_TUNE_TOP_LAYERS = 30
SEED = 42


def get_class_names(train_dir: Path) -> list[str]:
    """Read sorted class names from subdirectories of train_dir."""
    classes = sorted(p.name for p in train_dir.iterdir() if p.is_dir())
    if not classes:
        raise ValueError(f"No class subdirectories found in {train_dir}")
    return classes


def resolve_val_dir(data_dir: Path) -> Path:
    """Support either valid/ or val/ as the validation directory."""
    for name in ("valid", "val"):
        candidate = data_dir / name
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(f"Neither 'valid' nor 'val' directory found in {data_dir}")


def load_datasets(
    train_dir: Path, val_dir: Path, test_dir: Path, class_names: list[str]
) -> tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset]:
    """Load train, validation, and test datasets with shared MobileNetV2 preprocessing."""
    common_kwargs = {
        "labels": "inferred",
        "label_mode": "categorical",
        "class_names": class_names,
        "image_size": IMAGE_SIZE,
        "batch_size": BATCH_SIZE,
    }

    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir, shuffle=True, seed=SEED, **common_kwargs
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        val_dir, shuffle=False, **common_kwargs
    )
    test_ds = tf.keras.utils.image_dataset_from_directory(
        test_dir, shuffle=False, **common_kwargs
    )

    # Light augmentation applied only to training images before [-1, 1] scaling.
    data_augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal_and_vertical"),
            tf.keras.layers.RandomRotation(0.1),
            tf.keras.layers.RandomZoom(0.1),
        ],
        name="augmentation",
    )

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.map(
        lambda x, y: (preprocess_image(data_augmentation(x, training=True)), y),
        num_parallel_calls=autotune,
    ).prefetch(autotune)
    val_ds = val_ds.map(
        lambda x, y: (preprocess_image(x), y),
        num_parallel_calls=autotune,
    ).prefetch(autotune)
    test_ds = test_ds.map(
        lambda x, y: (preprocess_image(x), y),
        num_parallel_calls=autotune,
    ).prefetch(autotune)

    return train_ds, val_ds, test_ds


def build_model(num_classes: int) -> tuple[tf.keras.Model, tf.keras.Model]:
    """Build MobileNetV2 classifier with a frozen ImageNet backbone."""
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(*IMAGE_SIZE, 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=(*IMAGE_SIZE, 3))
    x = base_model(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs)
    return model, base_model


def main() -> None:
    train_dir = DATA_DIR / "train"
    val_dir = resolve_val_dir(DATA_DIR)
    test_dir = DATA_DIR / "test"

    class_names = get_class_names(train_dir)
    print(f"Found {len(class_names)} classes: {class_names}")

    train_ds, val_ds, test_ds = load_datasets(train_dir, val_dir, test_dir, class_names)
    model, base_model = build_model(len(class_names))

    # Phase 1: train classification head with frozen MobileNetV2 base.
    model.compile(
        optimizer=tf.keras.optimizers.Adam(),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    print("\n--- Phase 1: Training classification head ---")
    model.fit(train_ds, validation_data=val_ds, epochs=INITIAL_EPOCHS)

    # Phase 2: fine-tune top 30 layers of MobileNetV2 at a low learning rate.
    base_model.trainable = True
    for layer in base_model.layers[:-FINE_TUNE_TOP_LAYERS]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    print(f"\n--- Phase 2: Fine-tuning top {FINE_TUNE_TOP_LAYERS} layers ---")
    model.fit(train_ds, validation_data=val_ds, epochs=FINE_TUNE_EPOCHS)

    # Evaluate on test set and save artifacts.
    print("\n--- Evaluating on test set ---")
    test_loss, test_acc = model.evaluate(test_ds)
    print(f"Test loss: {test_loss:.4f} | Test accuracy: {test_acc:.4f}")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.save(MODEL_PATH)
    LABELS_PATH.write_text(json.dumps(class_names, indent=2), encoding="utf-8")
    print(f"Saved model to {MODEL_PATH}")
    print(f"Saved labels to {LABELS_PATH}")


if __name__ == "__main__":
    main()

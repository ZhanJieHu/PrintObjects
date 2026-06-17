from __future__ import annotations

import contextlib
import importlib.util
import io
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import numpy as np
import torch


ROOT = Path(__file__).resolve().parent
PRINT_OBJECTS_PATH = ROOT / "PrintObjects2.9.py"


@dataclass
class TrainingSnapshot:
    epoch: int
    batch: dict
    metrics: dict
    activations: dict
    losses: list


def load_printobjects() -> ModuleType:
    """Load PrintObjects2.9.py even though its filename is not import-friendly."""
    spec = importlib.util.spec_from_file_location("printobjects29", PRINT_OBJECTS_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {PRINT_OBJECTS_PATH}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_training_snapshot() -> TrainingSnapshot:
    images = torch.arange(2 * 3 * 32 * 32, dtype=torch.float32).reshape(2, 3, 32, 32)
    images = images / 255.0
    masks = torch.arange(2 * 1 * 32 * 32, dtype=torch.int64).reshape(2, 1, 32, 32) % 3
    logits = torch.linspace(-1.0, 1.0, steps=2 * 3 * 32 * 32).reshape(2, 3, 32, 32)

    batch = {
        "images": images,
        "masks": masks,
        "class_names": ["background", "lesion", "organ"],
        "samples": [
            {
                "image_id": "case_0001",
                "original_size": (512, 512),
                "bbox_xyxy": np.array([32, 48, 420, 440], dtype=np.int64),
            },
            {
                "image_id": "case_0002",
                "original_size": (640, 512),
                "bbox_xyxy": np.array([18, 96, 500, 384], dtype=np.int64),
            },
        ],
    }

    return TrainingSnapshot(
        epoch=12,
        batch=batch,
        metrics={
            "confusion_matrix": np.array(
                [[100, 2, 3], [4, 87, 9], [0, 6, 93]], dtype=np.int64
            ),
            "dice_per_class": np.array([0.91, 0.74, 0.82], dtype=np.float32),
        },
        activations={
            "encoder_block1": torch.ones(2, 16, 16, 16),
            "decoder_logits": logits,
            "feature_pyramid": [
                torch.full((2, 8, 8), 0.25),
                torch.full((2, 8, 8), 0.50),
                torch.full((2, 8, 8), 0.75),
            ],
        },
        losses=[1.234, 0.987, 0.654],
    )


def render_snapshot_output() -> str:
    printobjects = load_printobjects()
    snapshot = build_training_snapshot()

    stream = io.StringIO()
    with contextlib.redirect_stdout(stream):
        printobjects.pobj(snapshot, prefix="snapshot", num_toprint=2)

    return stream.getvalue()


def assert_contains(output: str, expected: str) -> None:
    if expected not in output:
        raise AssertionError(f"Missing expected output:\n{expected}\n\nActual output:\n{output}")


def validate_output(output: str) -> None:
    expected_fragments = [
        "# snapshot: type=<class '__main__.TrainingSnapshot'>",
        "# snapshot.epoch = 12",
        "# snapshot.batch: type=dict, len=4",
        "# snapshot.batch['images']: type=<class 'torch.Tensor'>, shape=(2, 3, 32, 32), firstElem = 0.0",
        "# snapshot.batch['masks']: type=<class 'torch.Tensor'>, shape=(2, 1, 32, 32), firstElem = 0",
        "# snapshot.batch['class_names'] = ['background', 'lesion', 'organ']",
        "# snapshot.batch['samples'][0]['image_id'] = 'case_0001'",
        "# snapshot.metrics['confusion_matrix']: type=<class 'numpy.ndarray'>, shape=(3, 3), values=[[100, 2, 3], [4, 87, 9], [0, 6, 93]]",
        "# snapshot.activations['encoder_block1']: type=<class 'torch.Tensor'>, shape=(2, 16, 16, 16), firstElem = 1.0",
        "# snapshot.activations['feature_pyramid'][0]: type=<class 'torch.Tensor'>, shape=(2, 8, 8), firstElem = 0.25",
        "# snapshot.activations['feature_pyramid'][1]: type=<class 'torch.Tensor'>, shape=(2, 8, 8), firstElem = 0.5",
        "# snapshot.losses = [1.234, 0.987, 0.654]",
    ]

    for fragment in expected_fragments:
        assert_contains(output, fragment)

    truncated_fragment = "# snapshot.activations['feature_pyramid'][2]"
    if truncated_fragment in output:
        raise AssertionError(
            f"num_toprint=2 should omit the third feature map, but found {truncated_fragment}"
        )


def main() -> None:
    output = render_snapshot_output()
    print(output)
    validate_output(output)
    print("All PrintObjects assertions passed.")


if __name__ == "__main__":
    main()

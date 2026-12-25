"""Remove the hardware spec from checkpoints before publishing them (train.ppo saves the full spec inside).

The policy, critic, optimizer and training config stay. Loading and --resume keep working: both use the current
robot_spec.yaml, the saved copy was only documentation.

    uv run python scripts/strip_checkpoint.py results/m6/ckpt_final.pt [MORE.pt ...]
"""

import sys

import torch

NOTE = "trained on the private hardware spec of the real robot; the repo ships a demo robot"


def main(paths: list[str]) -> None:
    for path in paths:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        ckpt["spec"], ckpt["spec_note"] = None, NOTE
        torch.save(ckpt, path)
        print(f"stripped {path}")


if __name__ == "__main__":
    main(sys.argv[1:])

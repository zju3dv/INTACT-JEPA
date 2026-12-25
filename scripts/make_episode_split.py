#!/usr/bin/env python3
"""Write a train/validation/test split over whole episodes or demonstrations."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import stable_worldmodel as swm

from utils import (
    demonstration_groups,
    make_episode_split_manifest,
    save_episode_split_manifest,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", help="for example pusht_expert_train.lance")
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--replays-start-alike-in",
        metavar="COLUMN",
        default="state",
        help="episodes whose first row of this column is equal replay one demonstration",
    )
    parser.add_argument(
        "--split-replays",
        action="store_true",
        help="split episode by episode, even if that puts replays on both sides",
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"{args.output} exists and is never overwritten")

    column = args.replays_start_alike_in
    dataset = swm.data.load_dataset(
        args.dataset,
        transform=None,
        cache_dir=os.environ.get("LOCAL_DATASET_DIR"),
        keys_to_load=[column],
        keys_to_cache=[column],
    )
    manifest = make_episode_split_manifest(
        dataset,
        dataset_name=args.dataset,
        seed=args.seed,
        group_column=None if args.split_replays else column,
    )
    save_episode_split_manifest(manifest, args.output)

    groups = demonstration_groups(dataset, column)
    train, test = (np.unique(groups[manifest["splits"][name]]) for name in ("train", "test"))
    print(f"{groups.size} episodes replay {np.unique(groups).size} demonstrations")
    print(f"{test.size} demonstrations are tested, {np.isin(test, train).sum()} of them are also trained on")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

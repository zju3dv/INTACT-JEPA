"""Splits that keep every replay of a demonstration on one side.

PushT holds 185 demonstrations with 101 noisy replays each. Splitting its
episodes one by one puts replays of every demonstration on both sides.
"""

import json

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from train import build_dataloaders, training_episodes
from utils import (
    PreviousActionDataset,
    build_episode_split,
    demonstration_groups,
    get_column_stats,
    load_episode_split_manifest,
    make_episode_split_manifest,
    save_episode_split_manifest,
)

DEMONSTRATIONS, REPLAYS = 185, 101
GROUPS = np.repeat(np.arange(DEMONSTRATIONS), REPLAYS)


def absent_from_training(splits):
    return np.setdiff1d(GROUPS[splits["test"]], GROUPS[splits["train"]]).size


def test_group_split_keeps_every_replay_on_one_side():
    lengths = np.full(GROUPS.size, 125)
    by_episode = build_episode_split(lengths, seed=0)
    assert [by_episode[k].size for k in ("train", "val", "test")] == [14948, 1868, 1869]
    assert absent_from_training(by_episode) == 0

    by_group = build_episode_split(lengths, seed=0, groups=GROUPS)
    assert absent_from_training(by_group) == np.unique(GROUPS[by_group["test"]]).size == 19
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        assert not np.intersect1d(GROUPS[by_group[left]], GROUPS[by_group[right]]).size
    everything = np.sort(np.concatenate(list(by_group.values())))
    np.testing.assert_array_equal(everything, np.arange(GROUPS.size))


def test_default_split_is_unchanged():
    order = np.random.default_rng(7).permutation(1000)
    splits = build_episode_split(np.full(1000, 60), seed=7)
    np.testing.assert_array_equal(splits["train"], np.sort(order[:800]))
    np.testing.assert_array_equal(splits["val"], np.sort(order[800:900]))
    np.testing.assert_array_equal(splits["test"], np.sort(order[900:]))
    assert all(values.dtype == np.int64 for values in splits.values())


class Clips:
    """Ten demonstrations with three replays each, in the dataset's interface."""

    frameskip, num_steps, span = 5, 8, 40
    column_names = ("state", "action")

    def __init__(self):
        rng = np.random.default_rng(0)
        self.lengths = np.repeat(rng.integers(45, 60, 10), 3)
        self.offsets = np.r_[0, np.cumsum(self.lengths)[:-1]]
        self.group = np.repeat(np.arange(10), 3)
        self.episode = np.repeat(np.arange(30), self.lengths)
        self.state = rng.normal(size=(self.lengths.sum(), 7))
        self.state[self.offsets] = np.repeat(rng.normal(size=(10, 7)), 3, axis=0)
        # Each demonstration has actions of its own size, so leaked rows change the statistics.
        self.action = rng.normal(size=(self.lengths.sum(), 2)) + 10 * self.group[self.episode, None]
        self.clip_indices = [
            (episode, start)
            for episode, length in enumerate(self.lengths)
            for start in range(length - self.span + 1)
        ]

    def __len__(self):
        return len(self.clip_indices)

    def get_col_data(self, name):
        return getattr(self, name)

    def __getitem__(self, index):
        episode, start = self.clip_indices[index]
        first = self.offsets[episode] + start
        rows = self.action[first : first + self.span].reshape(self.num_steps, -1)
        return {"action": torch.from_numpy(rows).float(), "episode": episode}


@pytest.fixture
def manifest(tmp_path):
    path = tmp_path / "split.json"
    made = make_episode_split_manifest(Clips(), dataset_name="clips", seed=1, group_column="state")
    save_episode_split_manifest(made, path)
    return path


def config(path):
    return OmegaConf.create(
        {
            "seed": 3072,
            "train_split": 0.9,
            "episode_manifest": path and str(path),
            "loader": {"batch_size": 4, "num_workers": 0},
        }
    )


def test_replays_are_found_by_their_first_state():
    data = Clips()
    found = demonstration_groups(data, "state")
    assert np.unique(np.c_[found, data.group], axis=0).shape[0] == 10


def test_training_sees_only_training_episodes(manifest):
    data, cfg = Clips(), config(manifest)
    episodes = training_episodes(cfg, data)
    mean, std = get_column_stats(data, "action", episodes)
    train, validation = build_dataloaders(cfg, PreviousActionDataset(data, mean, std))

    splits = load_episode_split_manifest(manifest, dataset=data)["split_arrays"]
    seen = {int(e) for batch in train for e in batch["episode"]}
    checked = {int(e) for batch in validation for e in batch["episode"]}
    assert seen <= set(splits["train"].tolist())
    assert checked == set(splits["val"].tolist())
    assert not np.intersect1d(data.group[splits["train"]], data.group[splits["test"]]).size

    rows = data.action[np.isin(data.episode, splits["train"])]
    np.testing.assert_allclose(mean.numpy().ravel(), rows.mean(0))


def test_training_without_a_manifest_is_unchanged():
    data, cfg = Clips(), config(None)
    assert training_episodes(cfg, data) is None
    mean, std = get_column_stats(data, "action")
    train, validation = build_dataloaders(cfg, PreviousActionDataset(data, mean, std))
    order = torch.randperm(len(data), generator=torch.Generator().manual_seed(3072)).tolist()
    count = len(train.dataset)
    assert list(train.dataset.indices) == order[:count]
    assert list(validation.dataset.indices) == order[count:]


def test_manifest_with_a_demonstration_on_both_sides_is_refused(manifest):
    broken = json.loads(manifest.read_text())
    broken["splits"]["test"].append(broken["splits"]["train"].pop())
    manifest.write_text(json.dumps(broken))
    with pytest.raises(ValueError, match="both train and test"):
        load_episode_split_manifest(manifest)

from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def test_rollout_one_step_aligns_forward_actions_and_preserves_actor_history():
    import torch
    from jepa import JEPA

    class _Identity(torch.nn.Module):
        def forward(self, *args):
            return args[0]

    model = JEPA(encoder=_Identity(), predictor=_Identity(), action_encoder=_Identity())
    seen = []

    def spy_predict(emb_ctx, act_ctx):
        seen.append((emb_ctx[0, :, 0].tolist(), act_ctx[0, :, 0].tolist()))
        return torch.full((1, 1, 1), float(len(seen)))

    model.predict = spy_predict

    emb = torch.tensor([[[0.0]]])
    act_hist = torch.tensor([[[-1.0]]])
    expected_prev = [-1.0, 10.0, 20.0, 30.0]
    for idx, a_val in enumerate([10.0, 20.0, 30.0, 40.0]):
        assert act_hist[0, -1, 0].item() == expected_prev[idx]
        emb, act_hist = model.rollout_one_step(
            emb, torch.tensor([[a_val]]), act_hist, history_size=3
        )

    assert seen == [
        ([0.0], [10.0]),
        ([0.0, 1.0], [10.0, 20.0]),
        ([0.0, 1.0, 2.0], [10.0, 20.0, 30.0]),
        ([1.0, 2.0, 3.0], [20.0, 30.0, 40.0]),
    ]
    assert act_hist[0, -1, 0].item() == 40.0


def test_verify_data_requires_pusht_hdf5_for_eval_unless_train_only(tmp_path):
    datasets = tmp_path / "datasets"
    (datasets / "pusht_expert_train.lance").mkdir(parents=True)
    (datasets / "ogbench").mkdir(parents=True)
    (datasets / "ogbench" / "cube_single_expert.h5").write_bytes(b"h5")
    (datasets / "reacher.h5").write_bytes(b"h5")
    (datasets / "tworoom.h5").write_bytes(b"h5")

    script = ROOT / "scripts" / "verify_data.py"
    missing_eval = subprocess.run(
        [sys.executable, str(script), "--root", str(tmp_path)],
        capture_output=True,
        text=True,
    )
    assert missing_eval.returncode != 0
    assert "pusht (eval): MISSING" in missing_eval.stdout

    train_only = subprocess.run(
        [sys.executable, str(script), "--root", str(tmp_path), "--train-only"],
        capture_output=True,
        text=True,
    )
    assert train_only.returncode == 0

    (datasets / "pusht_expert_train.h5").write_bytes(b"h5")
    complete = subprocess.run(
        [sys.executable, str(script), "--root", str(tmp_path)],
        capture_output=True,
        text=True,
    )
    assert complete.returncode == 0


def test_reacher_eval_configs_and_determinism_defaults():
    for rel in ("config/eval/reacher.yaml", "paper_runtime/config/eval/reacher.yaml"):
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert "dataset_name: reacher\n" in text
        assert "dmc/reacher_random" not in text

    for rel in ("config/train/intact_goal.yaml", "config/train/intact_waypoint.yaml"):
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert "deterministic_algorithms: true\n" in text

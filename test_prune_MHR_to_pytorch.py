import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
import pypose as pp
import torch
from pymomentum import geometry as pym_geometry

from mhr_hand import MHRHand
from prune_MHR_to_pytorch import (
    _active_parameters_from_joint_indices,
    _active_vertices_from_joint_indices,
    _cleanup_boundary,
    _hand_joint_regexes,
    _joint_indices_from_name_regexes,
    export_to_pytorch_model,
    prune_MHR,
)

sys.path.insert(0, (Path(__file__).resolve().parent / "MHR").as_posix())
from mhr.mhr import MHR, set_blendshape_parameter_sets

torch.manual_seed(42)
np.random.seed(42)

# Tolerances
VERTEX_ATOL = 1e-5
SKELETON_ATOL = 1e-5


def _report(test_name: str, max_diff: float, mean_diff: float, atol: float) -> bool:
    passed = max_diff < atol
    status = "PASSED" if passed else "FAILED"
    print(
        f"  [{test_name}] max_diff={max_diff:.2e}, mean_diff={mean_diff:.2e} | {status} (atol={atol:.0e})"
    )

    return passed


@torch.inference_mode()
def run_tests(
    side: str,
    lod: int,
    asset_dir: Path,
    angle_threshold: float,
    batch_size: int = 8,
) -> bool:
    print(f"\n{'=' * 70}")
    print(f"  Testing converted model consistency side={side}, lod={lod}")
    print(f"{'=' * 70}")

    activation_data = np.load(asset_dir / "corrective_activation.npz")
    blendshapes_data = np.load(asset_dir / f"corrective_blendshapes_lod{lod}.npz")

    character = pym_geometry.Character.load_fbx(
        (asset_dir / f"lod{lod}.fbx").as_posix(),
        (asset_dir / "compact_v6_1.model").as_posix(),
        load_blendshapes=True,
    )

    char_mhr = pym_geometry.Character.load_fbx(
        (asset_dir / f"lod{lod}.fbx").as_posix(),
        (asset_dir / "compact_v6_1.model").as_posix(),
        load_blendshapes=True,
    )
    char_mhr = char_mhr.with_blend_shape(char_mhr.blend_shape)
    set_blendshape_parameter_sets(char_mhr)
    mhr_model = MHR._create_model(
        char_mhr,
        (asset_dir / f"corrective_blendshapes_lod{lod}.npz").as_posix(),
        (asset_dir / "corrective_activation.npz").as_posix(),
        torch.device("cpu"),
    )

    pruned_character, pruned_activation_weights, pruned_blendshapes = prune_MHR(
        character=character,
        activation_data=activation_data,
        blendshapes_data=blendshapes_data,
        angle_threshold=angle_threshold,
        side=side,
    )

    with tempfile.TemporaryDirectory(prefix="mhr_hand_export_test_") as tmp_dir:
        ckpt_file = Path(tmp_dir) / f"{side}_lod{lod}.pth"
        export_to_pytorch_model(
            character=pruned_character,
            activation_weights=pruned_activation_weights,
            blendshapes=pruned_blendshapes,
            save_file=ckpt_file,
        )
        mhr_hand_model = MHRHand.from_file(ckpt_file.as_posix())

        mhr_hand_model.eval()

    random_pose = 3.0 * (
        torch.rand(batch_size, mhr_hand_model.num_pose_parameters) - 0.5
    )
    random_scale = 2.0 * (
        torch.randn(batch_size, mhr_hand_model.num_scaling_parameters) - 0.5
    )
    random_blend = 10.0 * torch.randn(batch_size, mhr_hand_model.num_blend_parameters)

    _mhr_hand_verts, _mhr_hand_skel = mhr_hand_model(
        pose_parameters=random_pose,
        scaling_parameters=random_scale,
        blend_parameters=random_blend,
    )

    joint_names = character.skeleton.joint_names
    regexes = _hand_joint_regexes(side)
    active_joint_indices = _joint_indices_from_name_regexes(joint_names, regexes)
    active_joint_indices = [
        0,
        1,
    ] + active_joint_indices  # Always keep body_world and root joints.

    is_active_vertices = _active_vertices_from_joint_indices(
        character.skin_weights, active_joint_indices
    )
    is_active_vertices = _cleanup_boundary(
        character.mesh.faces,
        character.mesh.vertices,
        is_active_vertices,
        angle_threshold_deg=angle_threshold,
    )
    is_active_vertices = torch.from_numpy(is_active_vertices)

    is_active_parameters = _active_parameters_from_joint_indices(
        character.parameter_transform, active_joint_indices
    )
    active_pose_indices = torch.where(
        torch.from_numpy(
            is_active_parameters
            & np.array(character.parameter_transform.pose_parameters)
        )
    )[0]
    active_scale_indices = torch.where(
        torch.from_numpy(
            is_active_parameters
            & np.array(character.parameter_transform.scaling_parameters)
        )
    )[0]

    full_blend_names = character.blend_shape.shape_names
    blend_indices = torch.tensor(
        [full_blend_names.index(n) for n in pruned_character.blend_shape.shape_names],
        dtype=torch.long,
    )

    full_model_params = torch.zeros(batch_size, character.parameter_transform.size)
    full_model_params[:, active_pose_indices[9:]] = random_pose
    full_model_params[:, active_scale_indices[1:]] = random_scale

    full_blend = torch.zeros(batch_size, len(full_blend_names))
    full_blend[:, blend_indices] = random_blend

    identity_coeffs = full_blend[:, :45]
    face_expr_coeffs = full_blend[:, 45:]

    mhr_verts, mhr_skel = mhr_model.forward(
        identity_coeffs=identity_coeffs,
        model_parameters=full_model_params,
        face_expr_coeffs=face_expr_coeffs,
        apply_correctives=True,
    )

    all_passed = True

    mhr_hand_verts = mhr_verts[:, is_active_vertices, :]
    if mhr_hand_verts.shape != _mhr_hand_verts.shape:
        print(
            f"  [Vertices shape] FAILED | reference={mhr_hand_verts.shape}, converted={_mhr_hand_verts.shape}"
        )
        all_passed = False

    mhr_hand_skel = mhr_skel[:, active_joint_indices[4:], :]
    if mhr_hand_skel.shape != _mhr_hand_skel.shape:
        print(
            f"  [Skeleton shape] FAILED | reference joints={mhr_hand_skel.shape[1]}, converted joints={_mhr_hand_skel.shape[1]}"
        )
        all_passed = False

    if not all_passed:
        return False

    inv_ref_skel = pp.Sim3(mhr_skel[:, active_joint_indices[3:4]]).Inv().tensor()
    mhr_hand_verts = pp.Sim3(inv_ref_skel).Act(mhr_hand_verts)
    mhr_hand_skel = (pp.Sim3(inv_ref_skel) @ pp.Sim3(mhr_hand_skel)).tensor()

    active_joint_indices = active_joint_indices[4:]

    vert_diff = (
        torch.linalg.norm(mhr_hand_verts - _mhr_hand_verts, ord=2, dim=-1) / 100.0
    )
    all_passed &= _report(
        "Vertices",
        vert_diff.max().item(),
        vert_diff.mean().item(),
        VERTEX_ATOL,
    )

    trans_max_diff, quat_max_diff, scale_max_diff = 0.0, 0.0, 0.0
    trans_mean_diffs, quat_mean_diffs, scale_mean_diffs = [], [], []
    for joint_idx in range(mhr_hand_skel.shape[1]):
        full_j = mhr_hand_skel[:, joint_idx].clone()
        pruned_j = _mhr_hand_skel[:, joint_idx].clone()

        d_trans = torch.abs(full_j[:, :3] - pruned_j[:, :3]) / 100.0
        d_quat = torch.abs(full_j[:, 3:7] - pruned_j[:, 3:7])
        d_scale = torch.abs(full_j[:, 7:] - pruned_j[:, 7:])

        trans_max_diff = max(trans_max_diff, d_trans.max().item())
        quat_max_diff = max(quat_max_diff, d_quat.max().item())
        scale_max_diff = max(scale_max_diff, d_scale.max().item())
        trans_mean_diffs.append(d_trans.mean().item())
        quat_mean_diffs.append(d_quat.mean().item())
        scale_mean_diffs.append(d_scale.mean().item())

    all_passed &= _report(
        "Skel translation",
        trans_max_diff,
        sum(trans_mean_diffs) / len(trans_mean_diffs),
        SKELETON_ATOL,
    )
    all_passed &= _report(
        "Skel quaternion",
        quat_max_diff,
        sum(quat_mean_diffs) / len(quat_mean_diffs),
        SKELETON_ATOL,
    )
    all_passed &= _report(
        "Skel scale",
        scale_max_diff,
        sum(scale_mean_diffs) / len(scale_mean_diffs),
        SKELETON_ATOL,
    )

    return all_passed


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--asset_dir", type=str, default="MHR/assets")
    parser.add_argument(
        "--sides",
        type=str,
        nargs="+",
        choices=["right", "left"],
        default=["right", "left"],
    )
    parser.add_argument(
        "--lods",
        type=int,
        nargs="+",
        choices=[0, 1, 2, 3, 4, 5, 6],
        default=[0, 1],
    )
    parser.add_argument(
        "--angle_thresholds",
        type=float,
        nargs="+",
        default=[165.0, 150.0],
    )
    parser.add_argument("--batch_size", type=int, default=8)
    args = parser.parse_args()

    asset_dir = Path(args.asset_dir)

    results: dict[str, bool] = {}
    for side in args.sides:
        for lod in args.lods:
            key = f"{side}_lod{lod}"
            results[key] = run_tests(
                side=side,
                lod=lod,
                asset_dir=asset_dir,
                batch_size=args.batch_size,
                angle_threshold=args.angle_thresholds[lod],
            )

    print(f"\n{'=' * 70}")
    print("  SUMMARY")
    print(f"{'=' * 70}")
    all_passed = True
    for key, passed in results.items():
        status = "PASSED" if passed else "FAILED"
        print(f"  {key}: {status}")
        all_passed &= passed
    print(f"\n  Overall: {'ALL PASSED' if all_passed else 'SOME FAILED'}")
    print(f"{'=' * 70}")

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())

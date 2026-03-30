import argparse
import re
from collections import defaultdict
from pathlib import Path
from typing import Literal

import numpy as np
import pypose as pp
import torch
from pymomentum import geometry as pym_geometry
from pymomentum.backend.utils import (
    calc_fk_prefix_multiplication_indices,
    flatten_skinning_weights_and_indices,
)

from mhr_hand import MHRHand


def _hand_joint_regexes(side: Literal["left", "right"]) -> list[str]:
    if side == "right":
        prefix = "r_"
    elif side == "left":
        prefix = "l_"
    else:
        raise ValueError("side must be 'right'/'left' or 'r'/'l'")

    return [
        rf"^{prefix}wrist$",
        rf"^{prefix}wrist_twist$",
        rf"^{prefix}thumb(?:\d+|_null)$",
        rf"^{prefix}index(?:\d+|_null)$",
        rf"^{prefix}middle(?:\d+|_null)$",
        rf"^{prefix}ring(?:\d+|_null)$",
        rf"^{prefix}pinky(?:\d+|_null)$",
    ]


def _joint_indices_from_name_regexes(
    joint_names: list[str], regexes: list[str]
) -> list[int]:
    patterns = [re.compile(r) for r in regexes]
    joint_indices: list[int] = []
    for i, name in enumerate(joint_names):
        if any(p.search(name) for p in patterns):
            joint_indices.append(i)
    joint_indices = sorted(set(joint_indices))

    return joint_indices


def _active_vertices_from_joint_indices(
    skin_weights: pym_geometry.SkinWeights,
    joint_indices: list[int],
    threshold: float = 0.8,
) -> np.ndarray:
    is_active_vertices = (
        np.sum(
            skin_weights.weight
            * np.isin(
                skin_weights.index,
                [idx for idx in joint_indices if idx not in [0, 1]],
            ),
            axis=1,
        )
        >= threshold
    )

    return is_active_vertices


def _cleanup_boundary(
    faces: np.ndarray,
    vertices: np.ndarray,
    is_active_vertices: np.ndarray,
    angle_threshold_deg: float = 165.0,
    max_iterations: int = 1000,
) -> np.ndarray:
    is_active_vertices = is_active_vertices.copy()

    body_centroid = vertices[is_active_vertices].mean(axis=0)

    for _ in range(max_iterations):
        is_active_faces = (
            is_active_vertices[faces[:, 0]]
            & is_active_vertices[faces[:, 1]]
            & is_active_vertices[faces[:, 2]]
        )
        active_face_indices = np.nonzero(is_active_faces)[0]
        if len(active_face_indices) == 0:
            break

        edge_to_count: dict[tuple[int, int], int] = defaultdict(int)
        vertex_to_face: dict[int, list[int]] = defaultdict(list)
        for fi in active_face_indices:
            v0, v1, v2 = (
                int(faces[fi, 0]),
                int(faces[fi, 1]),
                int(faces[fi, 2]),
            )
            vertex_to_face[v0].append(fi)
            vertex_to_face[v1].append(fi)
            vertex_to_face[v2].append(fi)
            for e in [
                (min(v0, v1), max(v0, v1)),
                (min(v0, v2), max(v0, v2)),
                (min(v1, v2), max(v1, v2)),
            ]:
                edge_to_count[e] += 1

        boundary_adj: dict[int, set[int]] = defaultdict(set)
        for (va, vb), cnt in edge_to_count.items():
            if cnt == 1:
                boundary_adj[va].add(vb)
                boundary_adj[vb].add(va)

        removable: set[int] = set()
        for v, neighbors in boundary_adj.items():
            if len(neighbors) != 2:
                continue

            neighbor_a, neighbor_c = list(neighbors)
            pos_v = vertices[v].astype(np.float64)
            pos_a = vertices[neighbor_a].astype(np.float64)
            pos_c = vertices[neighbor_c].astype(np.float64)

            vec_to_a = pos_a - pos_v
            vec_to_c = pos_c - pos_v
            len_to_a = np.linalg.norm(vec_to_a)
            len_to_c = np.linalg.norm(vec_to_c)
            if len_to_a < 1e-12 or len_to_c < 1e-12:
                continue

            cos_angle = np.clip(
                np.dot(vec_to_a, vec_to_c) / (len_to_a * len_to_c), -1.0, 1.0
            )
            angle = np.degrees(np.arccos(cos_angle))
            if angle >= angle_threshold_deg:
                continue

            if np.dot((pos_a + pos_c) * 0.5 - pos_v, body_centroid - pos_v) > 0:
                removable.add(v)

        if not removable:
            break

        for v in removable:
            is_active_vertices[v] = False

    is_active_faces = (
        is_active_vertices[faces[:, 0]]
        & is_active_vertices[faces[:, 1]]
        & is_active_vertices[faces[:, 2]]
    )
    is_active_verts_final = np.zeros(len(is_active_vertices), dtype=bool)
    for fi in np.nonzero(is_active_faces)[0]:
        is_active_verts_final[faces[fi, 0]] = True
        is_active_verts_final[faces[fi, 1]] = True
        is_active_verts_final[faces[fi, 2]] = True

    return is_active_verts_final


def _active_parameters_from_joint_indices(
    parameter_transform: pym_geometry.ParameterTransform, joint_indices: list[int]
) -> np.ndarray:
    is_active_parameters = parameter_transform.parameters_for_joints(joint_indices)
    is_active_parameters = is_active_parameters & (
        parameter_transform.parameter_sets["rigid"]
        | parameter_transform.parameter_sets["handPose"]
        | parameter_transform.parameter_sets["handScale"]
    )

    return is_active_parameters


def _prune_blend_shape(blend_shape: pym_geometry.BlendShape) -> pym_geometry.BlendShape:
    base_shape = blend_shape.base_shape
    shape_vectors = blend_shape.shape_vectors
    shape_names = blend_shape.shape_names

    active_bs_indices = list(range(40, 45))

    pruned_blend_shape = pym_geometry.BlendShape.from_tensors(
        base_shape=base_shape,
        shape_vectors=shape_vectors[active_bs_indices],
        shape_names=[shape_names[idx] for idx in active_bs_indices],
    )

    return pruned_blend_shape


def _prune_pose_correctives_data(
    activation_data: dict[str, np.ndarray],
    blendshapes_data: dict[str, np.ndarray],
    active_joint_indices: list[int],
    is_active_vertices: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    sparse_mask = activation_data["posedirs_sparse_mask"]
    sparse_index = activation_data["0.sparse_indices"]
    sparse_weight = activation_data["0.sparse_weight"]

    dense_weight = np.zeros_like(sparse_mask, dtype=sparse_weight.dtype)
    dense_weight[sparse_index[0], sparse_index[1]] = sparse_weight

    blendshapes = blendshapes_data["corrective_blendshapes"]

    kept_feature_cols: list[int] = []
    for joint_idx in active_joint_indices:
        if joint_idx in [0, 1]:
            continue
        start = (joint_idx - 2) * 6  # Skip body_world and root joints.
        kept_feature_cols.extend(range(start, start + 6))
    kept_feature_cols = np.array(sorted(set(kept_feature_cols)))

    pruned_activation_weights = dense_weight[:, kept_feature_cols]
    pruned_blendshapes = blendshapes[:, is_active_vertices, :]

    is_valid_hiddens = np.any(
        np.abs(pruned_activation_weights) >= 1e-12, axis=1
    ) & np.any(np.abs(pruned_blendshapes) >= 1e-12, axis=(1, 2))

    pruned_activation_weights = pruned_activation_weights[is_valid_hiddens, :]
    pruned_blendshapes = pruned_blendshapes[is_valid_hiddens, :, :]

    return pruned_activation_weights, pruned_blendshapes


def prune_MHR(
    character: pym_geometry.Character,
    activation_data: dict[str, np.ndarray],
    blendshapes_data: dict[str, np.ndarray],
    angle_threshold: float,
    side: Literal["left", "right"] = "left",
) -> tuple[pym_geometry.Character, dict[str, np.ndarray], dict[str, np.ndarray]]:
    joint_names = character.skeleton.joint_names
    regexes = _hand_joint_regexes(side)
    active_joint_indices = _joint_indices_from_name_regexes(joint_names, regexes)
    active_joint_indices = [
        0,
        1,
    ] + active_joint_indices  # Always keep body_world and root joints

    is_active_vertices = _active_vertices_from_joint_indices(
        character.skin_weights, active_joint_indices
    )
    is_active_vertices = _cleanup_boundary(
        character.mesh.faces,
        character.mesh.vertices,
        is_active_vertices,
        angle_threshold_deg=angle_threshold,
    )
    pruned_character = pym_geometry.reduce_mesh_by_vertices(
        character, is_active_vertices
    )  # Before simplifying skeleton to preserve correct skinning weights

    pruned_blend_shape = _prune_blend_shape(pruned_character.blend_shape)

    is_active_parameters = _active_parameters_from_joint_indices(
        character.parameter_transform, active_joint_indices
    )
    pruned_character = pruned_character.simplify_parameter_transform(
        is_active_parameters
    )

    pruned_character = pruned_character.simplify_skeleton(active_joint_indices)

    pruned_collision_geometry = [
        geom
        for geom in pruned_character.collision_geometry
        if geom.parent not in [0, 1]
    ]  # After simplifying skeleton to get correct parent indices and transforms
    pruned_character = pruned_character.with_collision_geometry(
        pruned_collision_geometry
    )

    pruned_character = pruned_character.with_blend_shape(
        pruned_blend_shape
    )  # After simplifying skeleton to avoid resetting

    pruned_activation_weights, pruned_blendshapes = _prune_pose_correctives_data(
        activation_data, blendshapes_data, active_joint_indices, is_active_vertices
    )

    return pruned_character, pruned_activation_weights, pruned_blendshapes


def export_to_pytorch_model(
    character: pym_geometry.Character,
    activation_weights: np.ndarray,
    blendshapes: np.ndarray,
    save_file: Path,
):
    num_joints = (
        character.skeleton.size - 4
    )  # Exclude joints: body_world, root, wrist_twist, wrist
    num_vertices = character.mesh.vertices.shape[0]
    num_faces = character.mesh.faces.shape[0]

    num_pose_parameters = int(
        character.parameter_transform.pose_parameters.sum() - 9
    )  # Exclude joints: body_world, root, wrist_twist, wrist
    num_scaling_parameters = (
        int(character.parameter_transform.scaling_parameters.sum()) - 1
    )  # Exclude joints: hand
    num_blend_parameters = int(
        character.parameter_transform.blend_shape_parameters.sum()
    )

    num_pose_corrective_model_hiddens = activation_weights.shape[0]

    prefix_mul_indices = calc_fk_prefix_multiplication_indices(
        torch.tensor(
            list(filter(lambda x: x >= 4 - 1, character.skeleton.joint_parents)),
            dtype=torch.int64,
        )
        - 4
    )  # Exclude joints: body_world, root, wrist_twist, wrist

    skinning_indices = torch.tensor(
        character.skin_weights.index, dtype=torch.int64
    )  # [num_vertices, num_influences]
    skinning_weights = torch.tensor(
        character.skin_weights.weight, dtype=torch.float64
    )  # [num_vertices, num_influences]

    skinning_weight_sums = skinning_weights.sum(dim=1)  # [num_vertices,]
    skinning_weights /= skinning_weight_sums[:, None]
    skinning_indices_flattened, skinning_weights_flattened, vertex_indices_flattened = (
        flatten_skinning_weights_and_indices(skinning_weights, skinning_indices)
    )
    skinning_indices_flattened -= (
        4  # Exclude joints: body_world, root, wrist_twist, wrist
    )
    valid_skinning_mask = skinning_indices_flattened >= 0
    skinning_indices_flattened = skinning_indices_flattened[valid_skinning_mask]
    skinning_weights_flattened = skinning_weights_flattened[valid_skinning_mask]
    vertex_indices_flattened = vertex_indices_flattened[valid_skinning_mask]

    mhr_hand_model = MHRHand(
        num_joints=num_joints,
        num_vertices=num_vertices,
        num_faces=num_faces,
        num_pose_parameters=num_pose_parameters,
        num_scaling_parameters=num_scaling_parameters,
        num_blend_parameters=num_blend_parameters,
        num_pose_corrective_model_hiddens=num_pose_corrective_model_hiddens,
        prefix_mul_indices=prefix_mul_indices,
        skinning_indices_flattened=skinning_indices_flattened,
        skinning_weights_flattened=skinning_weights_flattened,
        vertex_indices_flattened=vertex_indices_flattened,
    )

    inv_bind_global_skel_states = pp.mat2Sim3(
        torch.tensor(character.inverse_bind_pose, dtype=torch.float64)
    )  # [num_joints + 4, 7], Sim(3)
    inv_ref_global_skel_states = inv_bind_global_skel_states[
        3:4
    ]  # [1, 7], Sim(3) Use wrist joint (index 3) as the reference frame
    inv_ref_global_skel_states_zero_trans = inv_ref_global_skel_states.clone()
    inv_ref_global_skel_states_zero_trans[:, :3] = 0.0

    shape_vectors = torch.tensor(
        character.blend_shape.shape_vectors, dtype=torch.float64
    )  # [num_blend_parameters, num_vertices, 3]
    shape_vectors = (
        inv_ref_global_skel_states_zero_trans[None, ...].Act(shape_vectors)
        * skinning_weight_sums[None, :, None]
    )
    shape_vectors = shape_vectors.reshape(
        shape_vectors.shape[0], -1
    )  # [num_blend_parameters, num_vertices * 3]
    mhr_hand_model.blend_shape_model.shape_vectors.copy_(shape_vectors)

    activation_weights = torch.tensor(activation_weights, dtype=torch.float64)
    activation_weights = activation_weights[
        :, 2 * 6 :
    ]  # Exclude joints: wrist_twist, wrist
    mhr_hand_model.pose_corrective_model.predictor[0].weight.data.copy_(
        activation_weights
    )
    blendshapes = torch.tensor(
        blendshapes, dtype=torch.float64
    )  # [num_pose_corrective_model_hiddens, num_vertices, 3]
    blendshapes = (
        inv_ref_global_skel_states_zero_trans[None, ...].Act(blendshapes)
        * skinning_weight_sums[None, :, None]
    )
    blendshapes = blendshapes.reshape(blendshapes.shape[0], -1).permute(
        1, 0
    )  # [num_vertices * 3, num_pose_corrective_model_hiddens]
    mhr_hand_model.pose_corrective_model.predictor[2].weight.data.copy_(blendshapes)

    parameter_limits = sorted(
        [parameter_limit.data.minmax for parameter_limit in character.parameter_limits],
        key=lambda x: x.model_parameter_index,
    )
    parameter_limits = torch.tensor(
        [
            [parameter_limit.min, parameter_limit.max]
            for parameter_limit in parameter_limits
        ],
        dtype=torch.float64,
    )  # [num_model_parameters, 2]

    parameter_transform = torch.tensor(
        character.parameter_transform.transform, dtype=torch.float64
    )  # [num_joints * 7, num_model_parameters]
    parameter_transform = parameter_transform[
        4 * 7 :, 6:-num_blend_parameters
    ]  # Exclude joints: body_world, root, wrist_twist, wrist and blend shape parameters
    is_active_model_parameters = (parameter_transform.abs() > 0).any(
        dim=0
    )  # [num_model_parameters,]
    parameter_transform = parameter_transform[:, is_active_model_parameters]
    parameter_transform = (
        parameter_transform.T
    )  # [num_model_parameters, num_joint_parameters]
    mhr_hand_model.kinematics_model.parameter_transforms.copy_(parameter_transform)

    joint_translation_offsets = torch.tensor(
        character.skeleton.offsets, dtype=torch.float64
    )
    joint_translation_offsets = joint_translation_offsets[
        4:, :
    ]  # Exclude joints: body_world, root, wrist_twist, wrist
    mhr_hand_model.kinematics_model.joint_translation_offsets.copy_(
        joint_translation_offsets
    )
    joint_prerotations = torch.tensor(
        character.skeleton.pre_rotations, dtype=torch.float64
    )
    joint_prerotations = joint_prerotations[
        4:, :
    ]  # Exclude joints: body_world, root, wrist_twist, wrist
    mhr_hand_model.kinematics_model.joint_prerotations.copy_(joint_prerotations)

    inv_bind_global_skel_states = (
        inv_bind_global_skel_states[4:] @ inv_ref_global_skel_states.Inv()
    )  # [num_joints, 7], Sim(3)
    mhr_hand_model.linear_blend_skinning.inv_bind_global_skel_states.copy_(
        inv_bind_global_skel_states
    )

    rest_vertices = torch.tensor(
        character.blend_shape.base_shape, dtype=torch.float64
    )  # [num_vertices, 3]
    rest_vertices = (
        inv_ref_global_skel_states.Act(rest_vertices) * skinning_weight_sums[:, None]
    )
    mhr_hand_model.rest_vertices.copy_(rest_vertices)

    faces = torch.tensor(character.mesh.faces, dtype=torch.int64)
    mhr_hand_model.faces.copy_(faces)

    parameter_limits = parameter_limits[is_active_model_parameters, :]
    assert parameter_limits.shape[0] == num_pose_parameters + num_scaling_parameters
    pose_parameter_limits = parameter_limits[:num_pose_parameters, :]
    scaling_parameter_limits = parameter_limits[num_pose_parameters:, :]
    mhr_hand_model.pose_parameter_limits.copy_(pose_parameter_limits)
    mhr_hand_model.scaling_parameter_limits.copy_(scaling_parameter_limits)

    state_dict = {
        "model": mhr_hand_model.state_dict(),
        "cfg": {
            "num_joints": num_joints,
            "num_vertices": num_vertices,
            "num_faces": num_faces,
            "num_pose_parameters": num_pose_parameters,
            "num_scaling_parameters": num_scaling_parameters,
            "num_blend_parameters": num_blend_parameters,
            "num_pose_corrective_model_hiddens": num_pose_corrective_model_hiddens,
            "prefix_mul_indices": prefix_mul_indices,
            "skinning_indices_flattened": mhr_hand_model.linear_blend_skinning.skinning_indices_flattened,
            "skinning_weights_flattened": mhr_hand_model.linear_blend_skinning.skinning_weights_flattened,
            "vertex_indices_flattened": mhr_hand_model.linear_blend_skinning.vertex_indices_flattened,
        },
    }
    torch.save(state_dict, save_file)


@torch.no_grad()
def main(asset_dir: Path, save_dir: Path):
    activation_data = np.load(asset_dir / "corrective_activation.npz")
    print(
        "Loaded full pose correctives activation with",
        activation_data["posedirs_sparse_mask"].shape,
    )

    sides = ["left", "right"]
    lods = [0, 1]
    angle_thresholds = [165.0, 150.0]
    for side in sides:
        for lod, angle_threshold in zip(lods, angle_thresholds):
            character = pym_geometry.Character.load_fbx(
                (asset_dir / f"lod{lod}.fbx").as_posix(),
                (asset_dir / "compact_v6_1.model").as_posix(),
                load_blendshapes=True,
            )
            print(
                f"\n[{side} LOD{lod}] Loaded full character:",
                "verts=",
                character.mesh.vertices.shape[0],
                "faces=",
                character.mesh.faces.shape[0],
                "joints=",
                character.skeleton.size,
                "parameters=",
                character.parameter_transform.size,
            )

            blendshapes_data = np.load(
                (asset_dir / f"corrective_blendshapes_lod{lod}.npz").as_posix()
            )
            print(
                f"[{side} LOD{lod}] Loaded full pose correctives blendshapes with",
                blendshapes_data["corrective_blendshapes"].shape,
            )

            pruned_character, pruned_activation_weights, pruned_blendshapes = prune_MHR(
                character=character,
                activation_data=activation_data,
                blendshapes_data=blendshapes_data,
                angle_threshold=angle_threshold,
                side=side,
            )
            print(
                f"[{side} LOD{lod}] Pruned character:",
                "verts=",
                pruned_character.mesh.vertices.shape[0],
                "faces=",
                pruned_character.mesh.faces.shape[0],
                "joints=",
                pruned_character.skeleton.size,
                "parameters=",
                pruned_character.parameter_transform.size,
            )
            print(
                f"[{side} LOD{lod}] Pruned pose correctives activation with",
                pruned_activation_weights.shape,
            )
            print(
                f"[{side} LOD{lod}] Pruned pose correctives blendshapes with",
                pruned_blendshapes.shape,
            )

            export_to_pytorch_model(
                character=pruned_character,
                activation_weights=pruned_activation_weights,
                blendshapes=pruned_blendshapes,
                save_file=save_dir / f"{side}_lod{lod}.pth",
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--asset_dir", type=str, default="MHR/assets")
    parser.add_argument("--save_dir", type=str, default="mhr_hand_ckpt")

    args = parser.parse_args()
    main(Path(args.asset_dir), Path(args.save_dir))

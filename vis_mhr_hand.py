import argparse
import time

import torch
import viser

from mhr_hand import MHRHand


def get_joint_to_param(mhr_hand_model: MHRHand):
    parameter_transforms = mhr_hand_model.kinematics_model.parameter_transforms.cpu()
    num_joints = mhr_hand_model.num_joints
    num_pose_parameters = mhr_hand_model.num_pose_parameters
    dof_names = ["tx", "ty", "tz", "rx", "ry", "rz", "s"]

    pose_param_info = {}
    for i in range(num_pose_parameters):
        row = parameter_transforms[i, : num_joints * 7].abs()
        max_idx = row.argmax().item()
        pose_param_info[i] = (max_idx // 7, dof_names[max_idx % 7])

    joint_to_params = {}
    for j in range(num_joints):
        params = []
        for i in range(num_pose_parameters):
            if pose_param_info[i][0] == j:
                params.append((i, pose_param_info[i][1]))
        joint_to_params[j] = params

    return joint_to_params


@torch.no_grad()
def main(args):
    mhr_hand_model = MHRHand.from_file(args.ckpt_file)
    mhr_hand_model.eval()

    joint_to_params = get_joint_to_param(mhr_hand_model)

    pose_parameters = torch.zeros(mhr_hand_model.num_pose_parameters)
    scaling_parameters = torch.zeros(mhr_hand_model.num_scaling_parameters)
    blend_parameters = torch.zeros(mhr_hand_model.num_blend_parameters)

    vertices, skel_states = mhr_hand_model(
        pose_parameters=pose_parameters[None, ...],
        scaling_parameters=scaling_parameters,
        blend_parameters=blend_parameters,
    )
    faces = mhr_hand_model.faces

    server = viser.ViserServer()

    mesh_handle = server.scene.add_mesh_simple(
        "/mesh",
        vertices=vertices[0].cpu().numpy() / 100.0,
        faces=faces.cpu().numpy(),
        opacity=0.8,
    )
    skeleton_handles = []
    for idx in range(len(skel_states[0])):
        skeleton_handle = server.scene.add_frame(
            f"/skeleton/joint_{idx}",
            wxyz=skel_states[0, idx, 3:7][[3, 0, 1, 2]],
            position=skel_states[0, idx, :3] / 100.0,
            scale=0.02,
        )
        server.scene.add_label(
            f"/skeleton/joint_{idx}/label",
            text=f"joint_{idx}",
        )
        skeleton_handles.append(skeleton_handle)

    changed = False

    def _set_param_update(value, idx, param_type):
        nonlocal changed
        if param_type == "pose":
            pose_parameters[idx] = value
        elif param_type == "scaling":
            scaling_parameters[idx] = value
        elif param_type == "blend":
            blend_parameters[idx] = value
        changed = True

    tab_group = server.gui.add_tab_group()

    with tab_group.add_tab("Pose"):
        pose_parameter_limits = mhr_hand_model.pose_parameter_limits.cpu().numpy()
        for j in range(mhr_hand_model.num_joints):
            for param_idx, dof in joint_to_params[j]:
                gui_slider = server.gui.add_slider(
                    f"joint_{j}_{dof}",
                    min=pose_parameter_limits[param_idx, 0],
                    max=pose_parameter_limits[param_idx, 1],
                    step=0.01,
                    initial_value=0.0,
                )

                @gui_slider.on_update
                def _(_, slider=gui_slider, i=param_idx):
                    _set_param_update(slider.value, i, "pose")

    with tab_group.add_tab("Scaling"):
        scaling_parameter_limits = mhr_hand_model.scaling_parameter_limits.cpu().numpy()
        for idx in range(mhr_hand_model.num_scaling_parameters):
            gui_slider = server.gui.add_slider(
                f"{idx}",
                min=scaling_parameter_limits[idx, 0],
                max=scaling_parameter_limits[idx, 1],
                step=0.01,
                initial_value=0.0,
            )

            @gui_slider.on_update
            def _(_, slider=gui_slider, i=idx):
                _set_param_update(slider.value, i, "scaling")

    with tab_group.add_tab("Blend"):
        for idx in range(mhr_hand_model.num_blend_parameters):
            gui_slider = server.gui.add_slider(
                f"{idx}", min=-10.0, max=10.0, step=0.01, initial_value=0.0
            )

            @gui_slider.on_update
            def _(_, slider=gui_slider, i=idx):
                _set_param_update(slider.value, i, "blend")

    while True:
        time.sleep(0.02)

        if changed:
            vertices, skel_states = mhr_hand_model(
                pose_parameters=pose_parameters[None, ...],
                scaling_parameters=scaling_parameters,
                blend_parameters=blend_parameters,
            )
            mesh_handle.vertices = vertices[0].cpu().numpy() / 100.0
            for idx in range(len(skel_states[0])):
                skeleton_handles[idx].wxyz = skel_states[0, idx, 3:7][[3, 0, 1, 2]]
                skeleton_handles[idx].position = skel_states[0, idx, :3] / 100.0

            changed = False


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_file", type=str, default="mhr_hand_ckpt/left_lod0.pth")

    args = parser.parse_args()
    main(args)

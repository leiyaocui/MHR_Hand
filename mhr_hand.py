import pypose as pp
import pypose.lietensor.operation as pp_ops
import torch


class EulerXYZToSO3Function(torch.autograd.Function):
    @staticmethod
    def forward(ctx, euler_angles: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(euler_angles)

        half_angles = 0.5 * euler_angles
        cr = torch.cos(half_angles[..., 0])
        sr = torch.sin(half_angles[..., 0])
        cp = torch.cos(half_angles[..., 1])
        sp = torch.sin(half_angles[..., 1])
        cy = torch.cos(half_angles[..., 2])
        sy = torch.sin(half_angles[..., 2])

        return torch.stack(
            [
                sr * cp * cy - cr * sp * sy,
                cr * sp * cy + sr * cp * sy,
                cr * cp * sy - sr * sp * cy,
                cr * cp * cy + sr * sp * sy,
            ],
            dim=-1,
        )

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor]:
        (euler_angles,) = ctx.saved_tensors

        # PyPose SO(3) ops propagate a left-trivialized tangent cotangent in
        # the first three quaternion storage slots. Pull it back to XYZ Euler.
        gx = grad_output[..., 0]
        gy = grad_output[..., 1]
        gz = grad_output[..., 2]
        pitch = euler_angles[..., 1]
        yaw = euler_angles[..., 2]
        cp = torch.cos(pitch)
        sp = torch.sin(pitch)
        cy = torch.cos(yaw)
        sy = torch.sin(yaw)

        grad = torch.stack(
            [gx * cp * cy + gy * cp * sy - gz * sp, -gx * sy + gy * cy, gz], dim=-1
        )

        return (grad,)


class BlendShapeModel(torch.nn.Module):
    def __init__(self, num_vertices: int, num_blend_parameters: int):
        super().__init__()

        self.num_vertices = num_vertices
        self.num_blend_parameters = num_blend_parameters

        self.register_buffer(
            "shape_vectors",
            torch.zeros((num_blend_parameters, num_vertices * 3), dtype=torch.float32),
        )  # [num_blend_parameters, num_vertices * 3]

    def forward(self, blend_parameters: torch.Tensor) -> torch.Tensor:
        """
        Args:
            blend_parameters: [B, num_blend_parameters]
        Returns:
            vertex_offsets: [B, num_vertices, 3]
        """

        vertex_offsets = (blend_parameters @ self.shape_vectors).reshape(
            blend_parameters.shape[0], self.num_vertices, 3
        )  # [B, num_vertices, 3]

        return vertex_offsets


class PoseCorrectiveShapeModel(torch.nn.Module):
    def __init__(self, num_joints: int, num_vertices: int, num_hiddens: int):
        super().__init__()

        self.num_joints = num_joints
        self.num_vertices = num_vertices

        self.predictor = torch.nn.Sequential(
            torch.nn.Linear(num_joints * 6, num_hiddens, bias=False),
            torch.nn.ReLU(),
            torch.nn.Linear(num_hiddens, num_vertices * 3, bias=False),
        )

        self.predictor.requires_grad_(False)

    def _joint_6d_rotations_from_joint_parameters(
        self, joint_parameters: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            joint_parameters: [B, num_joint_parameters]
        Returns:
            joint_6d_rotations: [B, num_joints, 6]
        """

        r = joint_parameters.reshape(joint_parameters.shape[0], self.num_joints, 7)[
            ..., 3:6
        ]  # [B, num_joints, 3], XYZ Euler angles

        rc = torch.cos(r)
        rs = torch.sin(r)
        cx = rc[..., 0]
        cy = rc[..., 1]
        cz = rc[..., 2]
        sx = rs[..., 0]
        sy = rs[..., 1]
        sz = rs[..., 2]

        rots = torch.stack(
            [
                cy * cz,
                -cx * sz + sx * sy * cz,
                sx * sz + cx * sy * cz,
                cy * sz,
                cx * cz + sx * sy * sz,
                -sx * cz + cx * sy * sz,
                -sy,
                sx * cy,
                cx * cy,
            ],
            dim=-1,
        ).reshape(
            joint_parameters.shape[0], self.num_joints, 3, 3
        )  # [B, num_joints, 3, 3]

        rots_6d = torch.cat(
            [rots[..., :, 0], rots[..., :, 1]], dim=-1
        )  # [B, num_joints, 6]

        return rots_6d

    def _pose_features_from_joint_parameters(
        self, joint_parameters: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            joint_parameters: [B, num_joint_parameters]
        Returns:
            pose_features: [B, num_joints * 6]
        """

        pose_features = self._joint_6d_rotations_from_joint_parameters(
            joint_parameters
        )  # [B, num_joints, 6]
        pose_features[..., 0] -= 1
        pose_features[..., 4] -= 1
        pose_features = pose_features.reshape(
            joint_parameters.shape[0], -1
        )  # [B, num_joints * 6]

        return pose_features

    def forward(self, joint_parameters: torch.Tensor) -> torch.Tensor:
        """
        Args:
            joint_parameters: [B, num_joint_parameters]
        Returns:
            vertex_offsets: [B, num_vertices, 3]
        """

        pose_features = self._pose_features_from_joint_parameters(
            joint_parameters
        )  # [B, num_joints * 6]
        vertex_offsets = self.predictor(pose_features).reshape(
            pose_features.shape[0], -1, 3
        )  # [B, num_vertices, 3]

        return vertex_offsets


class LocalSkelStateToGlobalFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        local_skel_states: pp.LieTensor,
        prefix_mul_indices: list[torch.Tensor],
        save_intermediate_results: bool = True,
    ) -> tuple[pp.LieTensor, list[pp.LieTensor]]:
        """
        Args:
            local_skel_states: [B, num_joints, 7], Sim(3)
            prefix_mul_indices: List of [child_index, parent_index] tensor pairs
        Returns:
            global_skel_states: [B, num_joints, 7], Sim(3)
            intermediate_results: List of [B, num_mul, 7], Sim(3) of intermediate skeleton states needed for backward pass
        """

        dtype = local_skel_states.dtype

        global_skel_states = (
            local_skel_states.clone().double()
        )  # [B, num_joints, 7], Sim(3)
        intermediate_results: list[pp.LieTensor] = []
        for prefix_mul_index in prefix_mul_indices:
            child = prefix_mul_index[0]
            parent = prefix_mul_index[1]

            states_parent = global_skel_states.index_select(-2, parent)
            states_child = global_skel_states.index_select(-2, child)

            if save_intermediate_results:
                intermediate_results.append(
                    states_child.clone()
                )  # [B, num_mul, 7], Sim(3)

            global_skel_states.index_copy_(-2, child, states_parent @ states_child)

        global_skel_states = global_skel_states.to(dtype)

        return global_skel_states, intermediate_results

    @staticmethod
    def setup_context(ctx, inputs, outputs):
        (_, prefix_mul_indices, _) = inputs
        (global_skel_states, intermediate_results) = outputs
        ctx.save_for_backward(
            global_skel_states.clone()  # Need to clone as it's modified in-place
        )
        ctx.intermediate_results = intermediate_results
        ctx.prefix_mul_indices = prefix_mul_indices

    @staticmethod
    def backward(
        ctx, grads_global_skel_state: torch.Tensor, _0
    ) -> tuple[torch.Tensor, None]:
        """
        Args:
            grads_global_skel_state: [B, num_joints, 8]
        Returns:
            grads_local_skel_state: [B, num_joints, 8]
        """

        (global_skel_states,) = ctx.saved_tensors  # [B, num_joints, 8], Sim(3)
        intermediate_results = ctx.intermediate_results  # List of [B, num_mul, 8], Sim(3) of intermediate skeleton states needed for backward pass
        prefix_mul_indices = (
            ctx.prefix_mul_indices
        )  # List of [child_index, parent_index] tensor pairs

        dtype = global_skel_states.dtype

        grads_local_skel_state = grads_global_skel_state.clone().double()
        global_skel_states = global_skel_states.clone().double()

        for prefix_mul_index, states_child_original in list(
            zip(prefix_mul_indices, intermediate_results)
        )[::-1]:
            child = prefix_mul_index[0]
            parent = prefix_mul_index[1]

            states_parent = global_skel_states.index_select(
                -2, parent
            )  # [B, num_mul, 8], Sim(3)

            grads_state_child = grads_local_skel_state.index_select(
                -2, child
            )  # [B, num_mul, 8]

            zero = torch.zeros(
                grads_state_child.shape[:-1] + (1,),
                device=grads_state_child.device,
                dtype=grads_state_child.dtype,
            )
            grads_parent_accum = torch.cat([grads_state_child[..., :-1], zero], dim=-1)
            grads_child_original = torch.cat(
                [
                    (
                        grads_state_child[..., :-1].unsqueeze(-2)
                        @ pp_ops.Sim3_Adj(states_parent.tensor())
                    ).squeeze(-2),
                    zero,
                ],
                dim=-1,
            )

            grads_local_skel_state.index_copy_(-2, child, grads_child_original)
            grads_local_skel_state.index_add_(-2, parent, grads_parent_accum)
            global_skel_states.index_copy_(-2, child, states_child_original)

        grads_local_skel_state = grads_local_skel_state.to(dtype)

        return grads_local_skel_state, None, None


class LocalSkelStateCompositionFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        local_skel_translations: torch.Tensor,
        local_skel_rotations: torch.Tensor,
        local_skel_scales: torch.Tensor,
    ) -> torch.Tensor:
        local_skel_states = torch.cat(
            [local_skel_translations, local_skel_rotations, local_skel_scales], dim=-1
        )  # [B, num_joints, 8], (tx, ty, tz, qx, qy, qz, qw, s)
        ctx.save_for_backward(local_skel_states)

        return local_skel_states

    @staticmethod
    def backward(
        ctx, grad_output: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        (local_skel_states,) = ctx.saved_tensors

        zero_qw = torch.zeros(
            grad_output.shape[:-1] + (1,),
            device=grad_output.device,
            dtype=grad_output.dtype,
        )

        identity_q = torch.zeros(
            grad_output.shape[:-1] + (4,),
            device=grad_output.device,
            dtype=grad_output.dtype,
        )
        identity_q[..., 3] = 1

        one_scale = torch.ones(
            grad_output.shape[:-1] + (1,),
            device=grad_output.device,
            dtype=grad_output.dtype,
        )

        grad_after_translation = (
            grad_output[..., :-1].unsqueeze(-2)
            @ pp_ops.Sim3_Adj(
                torch.cat([local_skel_states[..., :3], identity_q, one_scale], dim=-1)
            )
        ).squeeze(-2)

        grad_local_skel_translations = grad_output[..., :3]
        grad_local_skel_rotations = torch.cat(
            [grad_after_translation[..., 3:6], zero_qw], dim=-1
        )
        grad_local_skel_scales = (
            grad_after_translation[..., 6:7] / local_skel_states[..., 7:8]
        )

        return (
            grad_local_skel_translations,
            grad_local_skel_rotations,
            grad_local_skel_scales,
        )


class KinematicsModel(torch.nn.Module):
    def __init__(
        self,
        num_joints: int,
        num_pose_parameters: int,
        num_scaling_parameters: int,
        prefix_mul_indices: list[torch.Tensor],
    ):
        super().__init__()

        self.num_joints = num_joints
        self.num_pose_parameters = num_pose_parameters
        self.num_scaling_parameters = num_scaling_parameters

        self.register_buffer(
            "parameter_transforms",
            torch.zeros(
                (num_pose_parameters + num_scaling_parameters, num_joints * 7),
                dtype=torch.float32,
            ),
        )  # [num_model_parameters, num_joint_parameters]
        self.register_buffer(
            "joint_translation_offsets",
            torch.zeros((num_joints, 3), dtype=torch.float32),
        )  # [num_joints, 3]
        self.register_buffer(
            "joint_prerotations",
            pp.identity_SO3(num_joints, dtype=torch.float32).tensor(),
        )  # [num_joints, 4], (qx, qy, qz, qw)

        self.register_buffer(
            "prefix_mul_indices", torch.cat(prefix_mul_indices, dim=1).to(torch.int64)
        )
        self.prefix_mul_indices_split_sizes = [t.shape[1] for t in prefix_mul_indices]

    def model_parameters_to_joint_parameters(
        self, pose_parameters: torch.Tensor, scaling_parameters: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            pose_parameters: [B, num_pose_parameters]
            scaling_parameters: [B, num_scaling_parameters]
        Returns:
            joint_parameters: [B, num_joint_parameters]
        """

        joint_parameters = (
            torch.cat([pose_parameters, scaling_parameters], dim=-1)
            @ self.parameter_transforms
        )  # [B, num_joint_parameters]

        return joint_parameters

    def joint_parameters_to_local_skel_states(
        self, joint_parameters: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            joint_parameters: [B, num_joint_parameters]
        Returns:
            local_skel_states: [B, num_joints, 8], (tx, ty, tz, qx, qy, qz, qw, s)
        """

        joint_parameters = joint_parameters.reshape(
            joint_parameters.shape[0], self.num_joints, 7
        )  # [B, num_joints, 7]

        local_skel_scales = torch.exp(
            0.6931471824645996 * joint_parameters[..., 6:7]
        )  # [B, num_joints, 1], the constant here is ln(2.0)
        local_skel_translations = (
            joint_parameters[..., :3] + self.joint_translation_offsets[None, ...]
        )  # [B, num_joints, 3]
        local_skel_rotations = (
            pp.SO3(self.joint_prerotations[None, ...])
            @ pp.SO3(EulerXYZToSO3Function.apply(joint_parameters[..., 3:6]))
        ).tensor()  # [B, num_joints, 4], (qx, qy, qz, qw)

        local_skel_states = LocalSkelStateCompositionFunction.apply(
            local_skel_translations, local_skel_rotations, local_skel_scales
        )  # [B, num_joints, 8], (tx, ty, tz, qx, qy, qz, qw, s)

        return local_skel_states

    def local_skel_states_to_global(
        self, local_skel_states: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            local_skel_states: [B, num_joints, 8], (tx, ty, tz, qx, qy, qz, qw, s)
        Returns:
            global_skel_states: [B, num_joints, 8], (tx, ty, tz, qx, qy, qz, qw, s)
        """

        if self.training:
            global_skel_states, _ = LocalSkelStateToGlobalFunction.apply(
                pp.Sim3(local_skel_states),
                torch.split(
                    self.prefix_mul_indices, self.prefix_mul_indices_split_sizes, dim=1
                ),
            )  # [B, num_joints, 8], Sim(3)
        else:
            global_skel_states, _ = LocalSkelStateToGlobalFunction.forward(
                pp.Sim3(local_skel_states),
                torch.split(
                    self.prefix_mul_indices, self.prefix_mul_indices_split_sizes, dim=1
                ),
                save_intermediate_results=False,
            )  # [B, num_joints, 8], Sim(3)
        global_skel_states = global_skel_states.tensor()

        return global_skel_states

    def forward(
        self,
        pose_parameters: torch.Tensor,
        scaling_parameters: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            pose_parameters: [B, num_pose_parameters]
            scaling_parameters: [B, num_scaling_parameters]
        Returns:
            global_skel_states: [B, num_joints, 8], (tx, ty, tz, qx, qy, qz, qw, s)
            joint_parameters (optional): [B, num_joint_parameters]
        """

        joint_parameters = self.model_parameters_to_joint_parameters(
            pose_parameters, scaling_parameters
        )  # [B, num_joint_parameters]
        local_skel_states = self.joint_parameters_to_local_skel_states(
            joint_parameters
        )  # [B, num_joints, 8], (tx, ty, tz, qx, qy, qz, qw, s)
        global_skel_states = self.local_skel_states_to_global(
            local_skel_states
        )  # [B, num_joints, 8], (tx, ty, tz, qx, qy, qz, qw, s)

        return global_skel_states, joint_parameters


class LinearBlendSkinning(torch.nn.Module):
    def __init__(
        self,
        num_joints: int,
        num_vertices: int,
        skinning_indices_flattened: torch.Tensor,
        skinning_weights_flattened: torch.Tensor,
        vertex_indices_flattened: torch.Tensor,
    ):
        super().__init__()

        self.num_joints = num_joints
        self.num_vertices = num_vertices

        self.register_buffer(
            "inv_bind_global_skel_states",
            pp.identity_Sim3(num_joints, dtype=torch.float32).tensor(),
        )
        self.register_buffer(
            "skinning_indices_flattened", skinning_indices_flattened.to(torch.int64)
        )  # [num_influences,]
        self.register_buffer(
            "skinning_weights_flattened", skinning_weights_flattened.to(torch.float32)
        )  # [num_influences,]
        self.register_buffer(
            "vertex_indices_flattened", vertex_indices_flattened.to(torch.int64)
        )  # [num_influences,]

    def forward(self, global_skel_states: torch.Tensor, rest_vertices: torch.Tensor):
        """
        Args:
            global_skel_states: [B, num_joints, 8], (tx, ty, tz, qx, qy, qz, qw, s)
            rest_vertices: [B, num_vertices, 3]
        Returns:
            vertices: [B, num_vertices, 3]
        """

        vertex_offsets = torch.zeros_like(rest_vertices)  # [B, num_vertices, 3]
        vertex_offsets = vertex_offsets.index_add(
            -2,
            self.vertex_indices_flattened,
            (
                (
                    pp.Sim3(global_skel_states)
                    @ pp.Sim3(self.inv_bind_global_skel_states)
                )
                .index_select(-2, self.skinning_indices_flattened)
                .Act(rest_vertices.index_select(-2, self.vertex_indices_flattened))
                - rest_vertices.index_select(-2, self.vertex_indices_flattened)
            )
            * self.skinning_weights_flattened[None, :, None],
        )
        vertices = vertex_offsets + rest_vertices

        return vertices


class MHRHand(torch.nn.Module):
    def __init__(
        self,
        num_joints: int,
        num_vertices: int,
        num_faces: int,
        num_pose_parameters: int,
        num_scaling_parameters: int,
        num_blend_parameters: int,
        num_pose_corrective_model_hiddens: int,
        prefix_mul_indices: list[torch.Tensor],
        skinning_indices_flattened: torch.Tensor,
        skinning_weights_flattened: torch.Tensor,
        vertex_indices_flattened: torch.Tensor,
    ):
        super().__init__()

        self.num_joints = num_joints
        self.num_vertices = num_vertices
        self.num_faces = num_faces
        self.num_pose_parameters = num_pose_parameters
        self.num_scaling_parameters = num_scaling_parameters
        self.num_blend_parameters = num_blend_parameters

        self.blend_shape_model = BlendShapeModel(num_vertices, num_blend_parameters)
        self.pose_corrective_model = PoseCorrectiveShapeModel(
            num_joints, num_vertices, num_pose_corrective_model_hiddens
        )
        self.kinematics_model = KinematicsModel(
            num_joints,
            num_pose_parameters,
            num_scaling_parameters,
            prefix_mul_indices=prefix_mul_indices,
        )
        self.linear_blend_skinning = LinearBlendSkinning(
            num_joints,
            num_vertices,
            skinning_indices_flattened,
            skinning_weights_flattened,
            vertex_indices_flattened,
        )

        self.register_buffer(
            "rest_vertices", torch.zeros((num_vertices, 3), dtype=torch.float32)
        )  # [num_vertices, 3]
        self.register_buffer(
            "faces", torch.zeros((num_faces, 3), dtype=torch.int64)
        )  # [num_faces, 3]

        self.register_buffer(
            "pose_parameter_limits",
            torch.zeros((num_pose_parameters, 2), dtype=torch.float32),
        )  # [num_pose_parameters, 2]
        self.register_buffer(
            "scaling_parameter_limits",
            torch.zeros((num_scaling_parameters, 2), dtype=torch.float32),
        )  # [num_scaling_parameters, 2]

    @classmethod
    def from_file(cls, ckpt_file: str, device: str | torch.device = "cpu"):
        ckpt = torch.load(ckpt_file, map_location=device, weights_only=True)
        self = cls(**ckpt["cfg"]).to(device)
        self.load_state_dict(ckpt["model"])

        return self

    def forward(
        self,
        pose_parameters: torch.Tensor,
        scaling_parameters: torch.Tensor,
        blend_parameters: torch.Tensor,
        global_pose_parameters: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            pose_parameters: [B, num_pose_parameters]
            scaling_parameters: [B, num_scaling_parameters] or [num_scaling_parameters,]
            blend_parameters: [B, num_blend_parameters] or [num_blend_parameters,]
            global_pose_parameters (optional): [B, 8], (tx, ty, tz, qx, qy, qz, qw, s)
        Returns:
            vertices: [B, num_vertices, 3]
            global_skel_states: [B, num_joints, 8], (tx, ty, tz, qx, qy, qz, qw, s)
        """

        if scaling_parameters.ndim == 1:
            scaling_parameters = scaling_parameters[None, ...].expand(
                pose_parameters.shape[0], -1
            )
        if blend_parameters.ndim == 1:
            blend_parameters = blend_parameters[None, ...].expand(
                pose_parameters.shape[0], -1
            )

        # Compute vertices in rest pose
        rest_vertices = self.rest_vertices[None, ...] + self.blend_shape_model(
            blend_parameters
        )  # [B, num_vertices, 3]

        # Compute joint parameters (local) and skeleton state (global)
        global_skel_states, joint_parameters = self.kinematics_model(
            pose_parameters, scaling_parameters
        )  # [B, num_joints, 8], (tx, ty, tz, qx, qy, qz, qw, s), [B, num_joint_parameters]

        # Apply pose correctives
        rest_vertices = rest_vertices + self.pose_corrective_model(joint_parameters)

        # Compute vertices
        vertices = self.linear_blend_skinning(global_skel_states, rest_vertices)

        if global_pose_parameters is not None:
            global_skel_states = (
                pp.Sim3(global_pose_parameters[:, None, ...])
                @ pp.Sim3(global_skel_states)
            ).tensor()
            vertices = pp.Sim3(global_pose_parameters[:, None, ...]).Act(vertices)

        return vertices, global_skel_states

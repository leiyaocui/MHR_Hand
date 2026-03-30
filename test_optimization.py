import argparse
import sys
import time
from pathlib import Path

import torch
import viser

from mhr_hand import MHRHand

torch.manual_seed(42)


def test_optimization(
    ckpt_file: str,
    device: str = "cpu",
    lr: float = 1e-2,
    num_iters: int = 500,
    distance_threshold: float = 1e-4,
    visualize: bool = False,
    viser_server: viser.ViserServer | None = None,
) -> bool:
    print(f"\nLoading model from {ckpt_file} ...")
    model = MHRHand.from_file(ckpt_file, device=device)
    model.train()

    num_pose = model.num_pose_parameters
    num_scale = model.num_scaling_parameters
    num_blend = model.num_blend_parameters
    faces_np = model.faces.cpu().numpy()
    print(
        f"  joints={model.num_joints}, verts={model.num_vertices}, "
        f"pose={num_pose}, scale={num_scale}, blend={num_blend}"
    )

    random_pose = 1.0 * (torch.rand(1, num_pose, device=device) - 0.5)
    random_scale = 0.5 * (torch.randn(1, num_scale, device=device) - 0.5)
    random_blend = 10.0 * torch.randn(1, num_blend, device=device)

    with torch.no_grad():
        target_verts, _ = model(
            pose_parameters=random_pose,
            scaling_parameters=random_scale,
            blend_parameters=random_blend,
        )
    target_pc = target_verts.detach()
    print(f"  Target vertices: {target_pc.shape}")

    if visualize and viser_server is not None:
        viser_server.scene.add_mesh_simple(
            "/target",
            vertices=target_pc[0].cpu().numpy() / 100.0,
            faces=faces_np,
            opacity=0.5,
        )

        with torch.no_grad():
            init_verts, _ = model(
                pose_parameters=torch.zeros(1, num_pose, device=device),
                scaling_parameters=torch.zeros(1, num_scale, device=device),
                blend_parameters=torch.zeros(1, num_blend, device=device),
            )
        current_mesh_handle = viser_server.scene.add_mesh_simple(
            "/current",
            vertices=init_verts[0].cpu().detach().numpy() / 100.0,
            faces=faces_np,
            color=(0, 200, 0),
            opacity=0.8,
        )

    opt_pose = torch.nn.Parameter(torch.zeros(1, num_pose, device=device))
    opt_scale = torch.nn.Parameter(torch.zeros(1, num_scale, device=device))
    opt_blend = torch.nn.Parameter(torch.zeros(1, num_blend, device=device))
    optimizer = torch.optim.Adam([opt_pose, opt_scale, opt_blend], lr=lr)

    print(f"\n  Optimising for {num_iters} iters (lr={lr}) ...")
    for i in range(num_iters):
        optimizer.zero_grad()
        pred_verts, _ = model(
            pose_parameters=opt_pose,
            scaling_parameters=opt_scale,
            blend_parameters=opt_blend,
        )
        loss = torch.nn.functional.mse_loss(pred_verts, target_pc)
        if loss.item() < distance_threshold:
            print(f"    Early stopping at iter {i + 1} | distance = {loss.item():.6e}")
            if visualize and viser_server is not None:
                current_mesh_handle.vertices = (
                    pred_verts[0].cpu().detach().numpy() / 100.0
                )
            break

        loss.backward()
        optimizer.step()

        if (i + 1) % 50 == 0 or i == 0:
            print(f"    iter {i + 1:4d} | distance = {loss.item():.6e}")
            if visualize and viser_server is not None:
                current_mesh_handle.vertices = (
                    pred_verts[0].cpu().detach().numpy() / 100.0
                )

    with torch.no_grad():
        final_verts, _ = model(
            pose_parameters=opt_pose,
            scaling_parameters=opt_scale,
            blend_parameters=opt_blend,
        )
    vertex_l2 = torch.nn.functional.mse_loss(final_verts, target_pc).item()
    pose_param_rmse = ((opt_pose.data - random_pose) ** 2).mean().sqrt().item()
    scale_param_rmse = ((opt_scale.data - random_scale) ** 2).mean().sqrt().item()
    blend_param_rmse = ((opt_blend.data - random_blend) ** 2).mean().sqrt().item()
    param_rmse = (pose_param_rmse**2 + scale_param_rmse**2 + blend_param_rmse**2) ** 0.5

    print(f"\n  Mean vertex L2 error   : {vertex_l2:.6e}")
    print(f"  Pose param RMSE        : {pose_param_rmse:.6e}")
    print(f"  Scale param RMSE       : {scale_param_rmse:.6e}")
    print(f"  Blend param RMSE       : {blend_param_rmse:.6e}")
    print(f"  Total param RMSE       : {param_rmse:.6e}")

    passed = vertex_l2 < distance_threshold
    print(
        f"  [{'PASSED' if passed else 'FAILED'}] (threshold={distance_threshold:.0e})"
    )

    if visualize and viser_server is not None:
        current_mesh_handle.vertices = final_verts[0].cpu().detach().numpy() / 100.0

    return passed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_dir", type=str, default="mhr_hand_ckpt")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--lr", type=float, default=1e-1)
    parser.add_argument("--num_iters", type=int, default=5000)
    parser.add_argument("--threshold", type=float, default=1e-7)
    parser.add_argument("--vis", action="store_true")
    args = parser.parse_args()

    viser_server = None
    if args.vis:
        viser_server = viser.ViserServer()

    ckpt_files = sorted(f.as_posix() for f in Path(args.ckpt_dir).glob("*.pth"))
    if not ckpt_files:
        print(f"No .pth files found in {args.ckpt_dir}")
        return

    all_passed = True
    for ckpt in ckpt_files:
        print(f"\n{'=' * 60}")
        print(f"  {ckpt}")
        print(f"{'=' * 60}")
        all_passed &= test_optimization(
            ckpt_file=ckpt,
            device=args.device,
            lr=args.lr,
            num_iters=args.num_iters,
            distance_threshold=args.threshold,
            visualize=args.vis,
            viser_server=viser_server,
        )

    print(f"\n{'=' * 60}")
    print(f"  {'ALL TESTS PASSED' if all_passed else 'SOME TESTS FAILED'}")
    print(f"{'=' * 60}")

    if viser_server is not None:
        print("\nVisualization ready. Press Ctrl+C to exit.")
        try:
            while True:
                time.sleep(1.0)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    sys.exit(main())

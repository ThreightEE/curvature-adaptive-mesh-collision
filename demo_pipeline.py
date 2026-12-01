import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
import open3d.visualization.gui as gui
import open3d.visualization.rendering as rendering
import torch
import trimesh

from src.differentiable_collision import (
    create_interpolated_proxies,
    create_vertex_ellipsoids_torch,
    get_rotation_matrix,
    point_inside_ellipsoid,
    torch_point_ellipsoid_penetration,
    vectorized_calculate_ellipsoid_parameters,
)
from src.mesh_gap_analysis import ArMPCA, StandaloneMANOModel


def o3d_mesh_from_numpy(vertices, faces, color=[1, 1, 1]):
    """Create an Open3D TriangleMesh from numpy arrays."""
    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(vertices.astype(np.float64))
    mesh.triangles = o3d.utility.Vector3iVector(faces.astype(np.int32))
    mesh.compute_vertex_normals()
    mesh.paint_uniform_color(color)
    return mesh


def o3d_ellipsoid(center, radii, orientation, color):
    """Create an Open3D ellipsoid mesh with given center, radii, orientation, and color."""
    sphere = o3d.geometry.TriangleMesh.create_sphere(radius=1.0, resolution=8)
    transform = np.eye(4)
    transform[:3, :3] = orientation @ np.diag(radii)
    transform[:3, 3] = center
    sphere.transform(transform)
    sphere.paint_uniform_color(color)
    sphere.compute_vertex_normals()
    return sphere


def merge_o3d_meshes(meshes: list[o3d.geometry.TriangleMesh]) -> o3d.geometry.TriangleMesh:
    """
    Combines a list of Open3D TriangleMeshes into a single TriangleMesh while
    preserving individual vertex colors and normals.
    """
    if not meshes:
        return o3d.geometry.TriangleMesh()
    verts_list, tris_list, cols_list, norms_list = [], [], [], []
    v_offset = 0
    for m in meshes:
        v = np.asarray(m.vertices)
        t = np.asarray(m.triangles) + v_offset
        c = np.asarray(m.vertex_colors)
        n = np.asarray(m.vertex_normals)
        verts_list.append(v)
        tris_list.append(t)
        cols_list.append(c)
        norms_list.append(n)
        v_offset += len(v)

    combined = o3d.geometry.TriangleMesh()
    combined.vertices = o3d.utility.Vector3dVector(np.vstack(verts_list))
    combined.triangles = o3d.utility.Vector3iVector(np.vstack(tris_list))
    combined.vertex_colors = o3d.utility.Vector3dVector(np.vstack(cols_list))
    combined.vertex_normals = o3d.utility.Vector3dVector(np.vstack(norms_list))
    return combined


class TwoHandCollisionGUI:
    def __init__(
        self,
        vertices_left,
        faces_left,
        vertices_right,
        faces_right,
        trimesh_left,
        trimesh_right,
        mano_model,
        param_data_path="data/param_data.npy",
    ):
        self.show_meshes = True
        self.show_intermediate_proxies = True

        self.mano_model = mano_model
        self.device = mano_model.device

        self.faces_left = faces_left
        self.faces_right = faces_right
        self.vertices_left = vertices_left
        self.vertices_right = vertices_right
        self.trimesh_left = trimesh_left
        self.trimesh_right = trimesh_right

        self.o3d_mesh_left = None
        self.o3d_mesh_right = None

        self.left_rot = np.zeros(3)
        self.left_trans = np.zeros(3)
        self.right_rot = np.zeros(3)
        self.right_trans = np.zeros(3)

        self.betas_left = torch.zeros(1, 10, device=self.device)
        self.hand_pose_left = torch.zeros(1, 15, device=self.device)
        self.betas_right = torch.zeros(1, 10, device=self.device)
        self.hand_pose_right = torch.zeros(1, 15, device=self.device)

        self.n_pca_components_arm = 5
        self.arm_model = ArMPCA(
            model_file=param_data_path, n_components=self.n_pca_components_arm
        ).to(self.device)
        self.arm_faces_np = self.arm_model.faces

        self.static_left_arm_pca = torch.zeros(1, self.n_pca_components_arm, device=self.device)
        self.static_left_arm_R_axis = torch.tensor([[0.0, 0.0, 0.0]], device=self.device)
        self.static_left_arm_T = torch.tensor([[-0.25, 0.0, -0.15]], device=self.device)

        self.static_right_arm_pca = torch.zeros(1, self.n_pca_components_arm, device=self.device)
        self.static_right_arm_R_axis = torch.tensor([[0.0, 0.0, 0.0]], device=self.device)
        self.static_right_arm_T = torch.tensor([[0.25, 0.0, -0.15]], device=self.device)

        self.vertices_arm_left_np = None
        self.o3d_mesh_arm_left = None
        self.vertices_arm_right_np = None
        self.o3d_mesh_arm_right = None

        self.o3d_vertex_proxies_left = []
        self.o3d_vertex_proxies_right = []
        self.o3d_arm_proxies_left = []
        self.o3d_arm_proxies_right = []
        self.interp_proxies_left = []
        self.interp_proxies_right = []

        # Merged Open3D batches for fast 60-FPS rendering and instant translation
        self.batch_left_hand_proxies = None
        self.batch_right_hand_proxies = None
        self.batch_left_arm_proxies = None
        self.batch_right_arm_proxies = None
        self.batch_left_interp_proxies = None
        self.batch_right_interp_proxies = None

        self.right_ellipsoids = []
        self.left_intermediate_proxy_params = []

        self.update_all_meshes()
        self.compute_all_proxies()

        self.window = None
        self.scene = None
        self.prev_mouse_pos = None
        self.move_mode = False
        self.wireframe_material = None

    def update_all_meshes(self):
        device = self.device
        global_left = np.concatenate([self.left_rot, self.left_trans]).reshape(1, 6)
        global_left_tensor = torch.tensor(global_left, dtype=torch.float32, device=device)
        vertices_left, _ = self.mano_model.forward_kinematics(
            shape_params=self.betas_left,
            joint_angles=self.hand_pose_left,
            global_xfrom=global_left_tensor,
            is_right_hand=torch.tensor([False], device=device),
        )
        self.vertices_left = vertices_left[0].cpu().detach().numpy().astype(np.float32)
        self.trimesh_left = trimesh.Trimesh(vertices=self.vertices_left, faces=self.faces_left)

        if self.o3d_mesh_left is None:
            self.o3d_mesh_left = o3d_mesh_from_numpy(self.vertices_left, self.faces_left, color=[0, 0.5, 1])
        else:
            self.o3d_mesh_left.vertices = o3d.utility.Vector3dVector(self.vertices_left)
            self.o3d_mesh_left.compute_vertex_normals()

        global_right = np.concatenate([self.right_rot, self.right_trans]).reshape(1, 6)
        global_right_tensor = torch.tensor(global_right, dtype=torch.float32, device=device)
        vertices_right, _ = self.mano_model.forward_kinematics(
            shape_params=self.betas_right,
            joint_angles=self.hand_pose_right,
            global_xfrom=global_right_tensor,
            is_right_hand=torch.tensor([True], device=device),
        )
        self.vertices_right = vertices_right[0].cpu().detach().numpy().astype(np.float32)
        self.trimesh_right = trimesh.Trimesh(vertices=self.vertices_right, faces=self.faces_right)

        if self.o3d_mesh_right is None:
            self.o3d_mesh_right = o3d_mesh_from_numpy(self.vertices_right, self.faces_right, color=[1, 0.5, 0])
        else:
            self.o3d_mesh_right.vertices = o3d.utility.Vector3dVector(self.vertices_right)
            self.o3d_mesh_right.compute_vertex_normals()

        left_arm_vertices_batch, _ = self.arm_model(
            self.static_left_arm_pca, R_axis=self.static_left_arm_R_axis, T=self.static_left_arm_T
        )
        self.vertices_arm_left_np = left_arm_vertices_batch[0].cpu().detach().numpy().astype(np.float32)

        if self.o3d_mesh_arm_left is None:
            self.o3d_mesh_arm_left = o3d_mesh_from_numpy(self.vertices_arm_left_np, self.arm_faces_np, color=[0, 0.5, 1])
        else:
            self.o3d_mesh_arm_left.vertices = o3d.utility.Vector3dVector(self.vertices_arm_left_np)
            self.o3d_mesh_arm_left.compute_vertex_normals()

        right_arm_vertices_batch, _ = self.arm_model(
            self.static_right_arm_pca, R_axis=self.static_right_arm_R_axis, T=self.static_right_arm_T
        )
        self.vertices_arm_right_np = right_arm_vertices_batch[0].cpu().detach().numpy().astype(np.float32)

        if self.o3d_mesh_arm_right is None:
            self.o3d_mesh_arm_right = o3d_mesh_from_numpy(self.vertices_arm_right_np, self.arm_faces_np, color=[1, 0.5, 0])
        else:
            self.o3d_mesh_arm_right.vertices = o3d.utility.Vector3dVector(self.vertices_arm_right_np)
            self.o3d_mesh_arm_right.compute_vertex_normals()

        self.create_wrist_connections()

    def compute_hand_ellipsoid_proxies(self):
        device = self.device
        vertices_batch_t = torch.stack([
            torch.tensor(self.vertices_left, dtype=torch.float32, device=device),
            torch.tensor(self.vertices_right, dtype=torch.float32, device=device)
        ])
        faces_left_t = torch.tensor(self.faces_left, dtype=torch.long, device=device)
        faces_right_t = torch.tensor(self.faces_right, dtype=torch.long, device=device)

        params_left_dict = vectorized_calculate_ellipsoid_parameters(vertices_batch_t[0].unsqueeze(0), faces_left_t)
        params_right_dict = vectorized_calculate_ellipsoid_parameters(vertices_batch_t[1].unsqueeze(0), faces_right_t)

        centers_left_np = params_left_dict["centers"].squeeze(0).cpu().detach().numpy()
        radii_left_np = params_left_dict["radii"].squeeze(0).cpu().detach().numpy()
        orient_left_np = params_left_dict["orientations"].squeeze(0).cpu().detach().numpy()

        centers_right_np = params_right_dict["centers"].squeeze(0).cpu().detach().numpy()
        radii_right_np = params_right_dict["radii"].squeeze(0).cpu().detach().numpy()
        orient_right_np = params_right_dict["orientations"].squeeze(0).cpu().detach().numpy()

        self.o3d_vertex_proxies_left = []
        self.right_ellipsoids = []

        for i in range(centers_left_np.shape[0]):
            ellipsoid = o3d_ellipsoid(centers_left_np[i], radii_left_np[i], orient_left_np[i], color=[0, 0, 1])
            self.o3d_vertex_proxies_left.append(ellipsoid)

        self.o3d_vertex_proxies_right = []
        for i in range(centers_right_np.shape[0]):
            ellipsoid = o3d_ellipsoid(centers_right_np[i], radii_right_np[i], orient_right_np[i], color=[1, 0, 1])
            self.o3d_vertex_proxies_right.append(ellipsoid)
            self.right_ellipsoids.append({
                "center": centers_right_np[i].copy(),
                "radii": radii_right_np[i].copy(),
                "orient": orient_right_np[i].copy(),
            })

        print(f"Computed ellipsoid proxies for both hands. {len(self.o3d_vertex_proxies_left)} left, {len(self.o3d_vertex_proxies_right)} right")

    def compute_arm_ellipsoid_proxies(self):
        device = self.device
        vertices_arm_left_t = torch.tensor(self.vertices_arm_left_np, dtype=torch.float32, device=device).unsqueeze(0)
        vertices_arm_right_t = torch.tensor(self.vertices_arm_right_np, dtype=torch.float32, device=device).unsqueeze(0)
        faces_arm_t = torch.tensor(self.arm_faces_np, dtype=torch.long, device=device)

        centers_left_arm, ellipsoid_params_left_arm = create_vertex_ellipsoids_torch(vertices_arm_left_t, faces_arm_t)
        centers_right_arm, ellipsoid_params_right_arm = create_vertex_ellipsoids_torch(vertices_arm_right_t, faces_arm_t)

        centers_left_arm_np = centers_left_arm.squeeze(0).cpu().detach().numpy()
        radii_left_arm_np = ellipsoid_params_left_arm["radii"].squeeze(0).cpu().detach().numpy()
        orient_left_arm_np = ellipsoid_params_left_arm["orientations"].squeeze(0).cpu().detach().numpy()

        centers_right_arm_np = centers_right_arm.squeeze(0).cpu().detach().numpy()
        radii_right_arm_np = ellipsoid_params_right_arm["radii"].squeeze(0).cpu().detach().numpy()
        orient_right_arm_np = ellipsoid_params_right_arm["orientations"].squeeze(0).cpu().detach().numpy()

        self.o3d_arm_proxies_left = []
        for i in range(centers_left_arm_np.shape[0]):
            ellipsoid = o3d_ellipsoid(centers_left_arm_np[i], radii_left_arm_np[i], orient_left_arm_np[i], color=[0, 0, 1])
            self.o3d_arm_proxies_left.append(ellipsoid)

        self.o3d_arm_proxies_right = []
        for i in range(centers_right_arm_np.shape[0]):
            ellipsoid = o3d_ellipsoid(centers_right_arm_np[i], radii_right_arm_np[i], orient_right_arm_np[i], color=[1, 0, 1])
            self.o3d_arm_proxies_right.append(ellipsoid)
            self.right_ellipsoids.append({
                "center": centers_right_arm_np[i].copy(),
                "radii": radii_right_arm_np[i].copy(),
                "orient": orient_right_arm_np[i].copy(),
            })

        print(f"Computed ellipsoid proxies for both arms. {len(self.o3d_arm_proxies_left)} left, {len(self.o3d_arm_proxies_right)} right")

    def compute_all_proxies(self):
        self.right_ellipsoids = []
        self.left_intermediate_proxy_params = []
        self.o3d_vertex_proxies_left, self.o3d_vertex_proxies_right = [], []
        self.o3d_arm_proxies_left, self.o3d_arm_proxies_right = [], []
        self.interp_proxies_left, self.interp_proxies_right = [], []

        self.compute_hand_ellipsoid_proxies()
        self.compute_arm_ellipsoid_proxies()

        if self.show_intermediate_proxies:
            flatness_factor = 0.1
            interp_color = [0.6, 0.6, 0.6]
            centers_L, normals_L, radii_L = create_interpolated_proxies(self.vertices_left, self.faces_left)
            for i in range(len(centers_L)):
                spheroid_radii = np.array([radii_L[i], radii_L[i], radii_L[i] * flatness_factor])
                orientation = get_rotation_matrix(np.array([0, 0, 1]), normals_L[i])
                spheroid = o3d_ellipsoid(centers_L[i], spheroid_radii, orientation, interp_color)
                self.interp_proxies_left.append(spheroid)
                self.left_intermediate_proxy_params.append({"center": centers_L[i].copy(), "radii": spheroid_radii, "orient": orientation})

            centers_R, normals_R, radii_R = create_interpolated_proxies(self.vertices_right, self.faces_right)
            for i in range(len(centers_R)):
                spheroid_radii = np.array([radii_R[i], radii_R[i], radii_R[i] * flatness_factor])
                orientation = get_rotation_matrix(np.array([0, 0, 1]), normals_R[i])
                spheroid = o3d_ellipsoid(centers_R[i], spheroid_radii, orientation, interp_color)
                self.interp_proxies_right.append(spheroid)
                self.right_ellipsoids.append({"center": centers_R[i].copy(), "radii": spheroid_radii, "orient": orientation})

        self.batch_left_hand_proxies = merge_o3d_meshes(self.o3d_vertex_proxies_left)
        self.batch_right_hand_proxies = merge_o3d_meshes(self.o3d_vertex_proxies_right)
        self.batch_left_arm_proxies = merge_o3d_meshes(self.o3d_arm_proxies_left)
        self.batch_right_arm_proxies = merge_o3d_meshes(self.o3d_arm_proxies_right)
        self.batch_left_interp_proxies = merge_o3d_meshes(self.interp_proxies_left)
        self.batch_right_interp_proxies = merge_o3d_meshes(self.interp_proxies_right)

    def translate_right_side_fast(self, delta: np.ndarray):
        """
        Translates the Right Hand mesh, Right Arm mesh, and all Right-side proxy
        batches (Hand, Arm, and Intermediate) in-place by delta = [dx, dy, 0] in < 1ms.
        Prevents recalculating 3,284 meshes from scratch during mouse drag.
        """
        self.right_trans += delta
        self.vertices_right += delta
        self.vertices_arm_right_np += delta

        self.o3d_mesh_right.translate(delta)
        self.o3d_mesh_arm_right.translate(delta)
        self.batch_right_hand_proxies.translate(delta)
        self.batch_right_arm_proxies.translate(delta)
        if self.show_intermediate_proxies and self.batch_right_interp_proxies is not None:
            self.batch_right_interp_proxies.translate(delta)

        for p in self.right_ellipsoids:
            p["center"] = p["center"] + delta

        # Update scene geometries
        if self.show_meshes:
            self.scene.scene.remove_geometry("RightMesh")
            self.scene.scene.add_geometry("RightMesh", self.o3d_mesh_right, self.wireframe_material)
            self.scene.scene.remove_geometry("RightArmMesh")
            self.scene.scene.add_geometry("RightArmMesh", self.o3d_mesh_arm_right, self.wireframe_material)

        self.scene.scene.remove_geometry("RightHandProxiesBatch")
        self.scene.scene.add_geometry("RightHandProxiesBatch", self.batch_right_hand_proxies, self.wireframe_material)

        self.scene.scene.remove_geometry("RightArmProxiesBatch")
        self.scene.scene.add_geometry("RightArmProxiesBatch", self.batch_right_arm_proxies, self.wireframe_material)

        if self.show_intermediate_proxies and self.interp_proxies_right:
            self.scene.scene.remove_geometry("RightInterpProxiesBatch")
            self.scene.scene.add_geometry("RightInterpProxiesBatch", self.batch_right_interp_proxies, self.wireframe_material)

    def create_wrist_connections(self):
        hand_wrist_indices = [122, 118, 117, 119, 120, 108, 79, 78, 121, 214, 215, 279, 239, 234, 92, 38]
        arm_wrist_indices = self.arm_model.get_lower_vertex_indices()
        world_up = np.array([0.0, 1.0, 0.0])
        arm_primary_axis = np.array([0.0, 0.0, 1.0])
        initial_rotation = get_rotation_matrix(arm_primary_axis, np.array([0, 0, 1]))

        # Left Arm
        left_wrist_verts = self.vertices_left[hand_wrist_indices]
        wrist_centroid_L = np.mean(left_wrist_verts, axis=0)
        centered_verts_L = left_wrist_verts - wrist_centroid_L
        _, eigenvectors = np.linalg.eigh(np.cov(centered_verts_L, rowvar=False))
        plane_normal_L = eigenvectors[:, 0]
        if np.dot(plane_normal_L, wrist_centroid_L - np.mean(self.vertices_left, axis=0)) < 0:
            plane_normal_L = -plane_normal_L

        hand_z_axis_L = plane_normal_L
        hand_x_axis_L = np.cross(world_up, hand_z_axis_L)
        hand_x_axis_L /= np.linalg.norm(hand_x_axis_L) + 1e-8
        hand_y_axis_L = np.cross(hand_z_axis_L, hand_x_axis_L)
        target_rotation_L = np.stack([hand_x_axis_L, hand_y_axis_L, hand_z_axis_L], axis=1)
        final_rotation_L = target_rotation_L @ initial_rotation.T

        arm_wrist_center_L_before = np.mean(self.vertices_arm_left_np[arm_wrist_indices], axis=0)
        self.vertices_arm_left_np = (self.vertices_arm_left_np - arm_wrist_center_L_before) @ final_rotation_L.T + arm_wrist_center_L_before
        self.vertices_arm_left_np += wrist_centroid_L - np.mean(self.vertices_arm_left_np[arm_wrist_indices], axis=0)
        self.o3d_mesh_arm_left.vertices = o3d.utility.Vector3dVector(self.vertices_arm_left_np)
        self.o3d_mesh_arm_left.compute_vertex_normals()

        # Right Arm
        right_wrist_verts = self.vertices_right[hand_wrist_indices]
        wrist_centroid_R = np.mean(right_wrist_verts, axis=0)
        centered_verts_R = right_wrist_verts - wrist_centroid_R
        _, eigenvectors_R = np.linalg.eigh(np.cov(centered_verts_R, rowvar=False))
        plane_normal_R = eigenvectors_R[:, 0]
        if np.dot(plane_normal_R, wrist_centroid_R - np.mean(self.vertices_right, axis=0)) < 0:
            plane_normal_R = -plane_normal_R

        hand_z_axis_R = plane_normal_R
        hand_x_axis_R = np.cross(world_up, hand_z_axis_R)
        hand_x_axis_R /= np.linalg.norm(hand_x_axis_R) + 1e-8
        hand_y_axis_R = np.cross(hand_z_axis_R, hand_x_axis_R)
        target_rotation_R = np.stack([hand_x_axis_R, hand_y_axis_R, hand_z_axis_R], axis=1)
        final_rotation_R = target_rotation_R @ initial_rotation.T

        arm_wrist_center_R_before = np.mean(self.vertices_arm_right_np[arm_wrist_indices], axis=0)
        self.vertices_arm_right_np = (self.vertices_arm_right_np - arm_wrist_center_R_before) @ final_rotation_R.T + arm_wrist_center_R_before
        self.vertices_arm_right_np += wrist_centroid_R - np.mean(self.vertices_arm_right_np[arm_wrist_indices], axis=0)
        self.o3d_mesh_arm_right.vertices = o3d.utility.Vector3dVector(self.vertices_arm_right_np)
        self.o3d_mesh_arm_right.compute_vertex_normals()

    def _refresh_left_proxy_batches(self):
        self.batch_left_hand_proxies = merge_o3d_meshes(self.o3d_vertex_proxies_left)
        self.batch_left_arm_proxies = merge_o3d_meshes(self.o3d_arm_proxies_left)
        self.batch_left_interp_proxies = merge_o3d_meshes(self.interp_proxies_left)

        if self.scene.scene.has_geometry("LeftHandProxiesBatch"):
            self.scene.scene.remove_geometry("LeftHandProxiesBatch")
        self.scene.scene.add_geometry("LeftHandProxiesBatch", self.batch_left_hand_proxies, self.wireframe_material)

        if self.scene.scene.has_geometry("LeftArmProxiesBatch"):
            self.scene.scene.remove_geometry("LeftArmProxiesBatch")
        self.scene.scene.add_geometry("LeftArmProxiesBatch", self.batch_left_arm_proxies, self.wireframe_material)

        if self.show_intermediate_proxies and self.interp_proxies_left:
            if self.scene.scene.has_geometry("LeftInterpProxiesBatch"):
                self.scene.scene.remove_geometry("LeftInterpProxiesBatch")
            self.scene.scene.add_geometry("LeftInterpProxiesBatch", self.batch_left_interp_proxies, self.wireframe_material)

    def compute_and_color_overlap(self):
        device = self.device
        if not self.right_ellipsoids:
            return
        right_centers = torch.tensor(np.array([p["center"] for p in self.right_ellipsoids]), dtype=torch.float32, device=device).unsqueeze(0)
        right_radii = torch.tensor(np.array([p["radii"] for p in self.right_ellipsoids]), dtype=torch.float32, device=device).unsqueeze(0)
        right_orientations = torch.tensor(np.array([p["orient"] for p in self.right_ellipsoids]), dtype=torch.float32, device=device).unsqueeze(0)

        left_hand_points = torch.tensor(self.vertices_left, dtype=torch.float32, device=device).unsqueeze(0)
        hand_pen_matrix = torch_point_ellipsoid_penetration(left_hand_points, right_centers, right_radii, right_orientations)
        max_pen_per_hand_vertex, best_target = torch.max(hand_pen_matrix, dim=2)
        hand_vertex_penalties = max_pen_per_hand_vertex.squeeze(0).cpu().detach().numpy()

        colliding_mask = hand_vertex_penalties > 1e-6
        colliding_indices = np.where(colliding_mask)[0]
        best_targets_np = best_target.squeeze(0).cpu().detach().numpy()
        print(f"\nTotal collision events detected: {len(colliding_indices)}")
        if len(colliding_indices) > 0:
            print("Contact Feature Vector (first 10 events):")
            print("Format: (Left_Vertex_ID, Right_Proxy_ID, Penetration_Score)")
            for k, v_idx in enumerate(colliding_indices[:10], start=1):
                print(f"  {k:2d}: ({v_idx:<4d}, {best_targets_np[v_idx]:<4d}, {hand_vertex_penalties[v_idx]:.4f})")

        left_arm_points = torch.tensor(self.vertices_arm_left_np, dtype=torch.float32, device=device).unsqueeze(0)
        arm_pen_matrix = torch_point_ellipsoid_penetration(left_arm_points, right_centers, right_radii, right_orientations)
        arm_vertex_penalties = torch.max(arm_pen_matrix, dim=2)[0].squeeze(0).cpu().detach().numpy()

        left_interp_points_np = np.array([p["center"] for p in self.left_intermediate_proxy_params])
        if len(left_interp_points_np) > 0:
            left_interp_points = torch.tensor(left_interp_points_np, dtype=torch.float32, device=device).unsqueeze(0)
            interp_pen_matrix = torch_point_ellipsoid_penetration(left_interp_points, right_centers, right_radii, right_orientations)
            interp_penalties = torch.max(interp_pen_matrix, dim=2)[0].squeeze(0).cpu().detach().numpy()
        else:
            interp_penalties = np.array([])

        colliding_color = np.array([1.0, 0.0, 0.0])
        default_color_L = np.array([0.0, 0.0, 1.0])
        default_color_interp = np.array([0.6, 0.6, 0.6])

        for i, proxy_o3d in enumerate(self.o3d_vertex_proxies_left):
            new_color = colliding_color if hand_vertex_penalties[i] > 1e-6 else default_color_L
            proxy_o3d.paint_uniform_color(new_color)

        for i, proxy_o3d in enumerate(self.o3d_arm_proxies_left):
            new_color = colliding_color if arm_vertex_penalties[i] > 1e-6 else default_color_L
            proxy_o3d.paint_uniform_color(new_color)

        for i, proxy_o3d in enumerate(self.interp_proxies_left):
            new_color = colliding_color if interp_penalties[i] > 1e-6 else default_color_interp
            proxy_o3d.paint_uniform_color(new_color)

        self._refresh_left_proxy_batches()
        print("Updated colors for left-side proxies.")

    def compute_and_color_intermediate_overlap(self, vis):
        num_left_interp_proxies = len(self.left_intermediate_proxy_params)
        left_interp_penalties = np.zeros(num_left_interp_proxies)
        right_collision_targets = self.right_ellipsoids

        print(f"\n  Checking {num_left_interp_proxies} left intermediate proxy centers against {len(right_collision_targets)} right ellipsoid targets.")
        culled_checks = 0
        total_possible_checks = num_left_interp_proxies * len(right_collision_targets)
        actual_detailed_checks = 0

        for i in range(num_left_interp_proxies):
            left_interp_center = self.left_intermediate_proxy_params[i]["center"]
            max_penetration = 0.0
            for right_proxy_params in right_collision_targets:
                dist_sq = np.sum((left_interp_center - right_proxy_params["center"]) ** 2)
                max_rad_sq = (np.max(right_proxy_params["radii"])) ** 2
                if dist_sq > max_rad_sq:
                    culled_checks += 1
                    continue
                actual_detailed_checks += 1
                is_inside, penetration = point_inside_ellipsoid(
                    point=left_interp_center,
                    center=right_proxy_params["center"],
                    radii=right_proxy_params["radii"],
                    orientation=right_proxy_params["orient"],
                )
                if is_inside:
                    max_penetration = max(max_penetration, penetration)
            left_interp_penalties[i] = max_penetration

        print(f"  Finished computing intermediate proxy penalties. Culled {culled_checks}/{total_possible_checks} potential checks. Performed {actual_detailed_checks} detailed checks.")

        for i in range(num_left_interp_proxies):
            color = np.array([1.0, 0.0, 0.0]) if left_interp_penalties[i] > 1e-6 else np.array([0.6, 0.6, 0.6])
            self.interp_proxies_left[i].paint_uniform_color(color)

        self._refresh_left_proxy_batches()

    def analyze_arm_proxy_coverage(self):
        vertices = self.vertices_arm_right_np
        faces = self.arm_faces_np
        mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        edges = mesh.edges_unique
        edge_lengths = mesh.edges_unique_length

        longest_edge_idx = int(np.argmax(edge_lengths))
        max_edge_length = float(edge_lengths[longest_edge_idx])
        v1_idx, v2_idx = edges[longest_edge_idx]

        device = self.device
        vertices_tensor = torch.tensor(vertices, dtype=torch.float32, device=device).unsqueeze(0)
        faces_tensor = torch.tensor(faces, dtype=torch.long, device=device)
        _, params = create_vertex_ellipsoids_torch(vertices_tensor, faces_tensor)
        radii_np = params["radii"].squeeze(0)[:, 0].cpu().numpy()

        r1, r2 = float(radii_np[v1_idx]), float(radii_np[v2_idx])
        uncovered_gap = max(0.0, max_edge_length - r1 - r2)

        fig = plt.figure(figsize=(10, 7))
        ax = fig.add_subplot(111, projection="3d")
        ax.plot_trisurf(vertices[:, 0], vertices[:, 1], vertices[:, 2], triangles=faces, color="lightblue", alpha=0.2)
        v1, v2 = vertices[v1_idx], vertices[v2_idx]
        ax.plot([v1[0], v2[0]], [v1[1], v2[1]], [v1[2], v2[2]], color="red", linewidth=4, label=f"Longest Edge: {max_edge_length*1000:.1f}mm")
        ax.set_title(f"Arm Mesh Longest Edge Analysis (Uncovered Gap: {uncovered_gap*1000:.1f}mm)")
        ax.legend()
        plt.show()

    def on_mouse(self, event):
        if self.move_mode:
            if event.type == gui.MouseEvent.Type.BUTTON_DOWN and event.is_button_down(gui.MouseButton.LEFT):
                self.prev_mouse_pos = (event.x, event.y)
                return int(gui.Widget.EventCallbackResult.CONSUMED)
            elif event.type == gui.MouseEvent.Type.DRAG and self.prev_mouse_pos is not None and event.is_button_down(gui.MouseButton.LEFT):
                dx = event.x - self.prev_mouse_pos[0]
                dy = event.y - self.prev_mouse_pos[1]
                self.prev_mouse_pos = (event.x, event.y)

                delta = np.array([dx * 0.0006, -dy * 0.0006, 0.0], dtype=np.float32)
                self.translate_right_side_fast(delta)
                return int(gui.Widget.EventCallbackResult.CONSUMED)
            elif event.type == gui.MouseEvent.Type.BUTTON_UP:
                self.prev_mouse_pos = None
                return int(gui.Widget.EventCallbackResult.CONSUMED)
        return int(gui.Widget.EventCallbackResult.IGNORED)

    def on_key(self, event):
        if event.type == gui.KeyEvent.Type.UP:
            return int(gui.Widget.EventCallbackResult.HANDLED)
        if event.key == gui.KeyName.G:
            self.move_mode = not self.move_mode
            mode_label = "MOVE RIGHT HAND & ARM (Left-Drag Mouse)" if self.move_mode else "ROTATE 3D CAMERA (Left-Drag Mouse)"
            self.window.title = f"Two-Hand MANO Visualization — [Mode: {mode_label}]"
            print(f"\n>>> Switched Mode (G): {mode_label}")
            return int(gui.Widget.EventCallbackResult.HANDLED)
        elif event.key == gui.KeyName.C:
            self.compute_and_color_overlap()
            return int(gui.Widget.EventCallbackResult.HANDLED)
        elif event.key == gui.KeyName.V:
            self.compute_and_color_intermediate_overlap(self.scene)
            return int(gui.Widget.EventCallbackResult.HANDLED)
        elif event.key == gui.KeyName.A:
            self.analyze_arm_proxy_coverage()
            return int(gui.Widget.EventCallbackResult.HANDLED)
        return int(gui.Widget.EventCallbackResult.IGNORED)

    def run(self):
        gui.Application.instance.initialize()
        self.window = gui.Application.instance.create_window(
            "Two-Hand MANO Visualization — [Mode: ROTATE 3D CAMERA (Press G to Move Hand)]", 1600, 900
        )
        self.scene = gui.SceneWidget()
        self.scene.scene = rendering.Open3DScene(self.window.renderer)
        self.window.add_child(self.scene)

        self.wireframe_material = rendering.MaterialRecord()
        self.wireframe_material.shader = "defaultLit"

        if self.show_meshes:
            self.scene.scene.add_geometry("LeftMesh", self.o3d_mesh_left, self.wireframe_material)
            self.scene.scene.add_geometry("RightMesh", self.o3d_mesh_right, self.wireframe_material)
            self.scene.scene.add_geometry("LeftArmMesh", self.o3d_mesh_arm_left, self.wireframe_material)
            self.scene.scene.add_geometry("RightArmMesh", self.o3d_mesh_arm_right, self.wireframe_material)

        self.scene.scene.add_geometry("LeftHandProxiesBatch", self.batch_left_hand_proxies, self.wireframe_material)
        self.scene.scene.add_geometry("RightHandProxiesBatch", self.batch_right_hand_proxies, self.wireframe_material)
        self.scene.scene.add_geometry("LeftArmProxiesBatch", self.batch_left_arm_proxies, self.wireframe_material)
        self.scene.scene.add_geometry("RightArmProxiesBatch", self.batch_right_arm_proxies, self.wireframe_material)

        if self.show_intermediate_proxies:
            self.scene.scene.add_geometry("LeftInterpProxiesBatch", self.batch_left_interp_proxies, self.wireframe_material)
            self.scene.scene.add_geometry("RightInterpProxiesBatch", self.batch_right_interp_proxies, self.wireframe_material)

        all_verts = np.vstack([
            self.vertices_left,
            self.vertices_right,
            self.vertices_arm_left_np,
            self.vertices_arm_right_np,
        ])
        combined_bounds = o3d.geometry.AxisAlignedBoundingBox(
            min_bound=all_verts.min(axis=0).astype(np.float64),
            max_bound=all_verts.max(axis=0).astype(np.float64),
        )
        self.scene.setup_camera(60, combined_bounds, combined_bounds.get_center())

        self.scene.set_on_mouse(self.on_mouse)
        self.window.set_on_key(self.on_key)

        print("\n=== Controls ===")
        print("  [G] : Toggle between CAMERA ROTATE mode and MOVE RIGHT HAND & ARM mode")
        print("  [C] : Compute vectorized collisions & color colliding proxies RED")
        print("  [V] : Compute intermediate proxy collisions & print broad-phase culling stats")
        print("  [A] : Open 3D Arm Longest-Edge Gap Analysis window")
        gui.Application.instance.run()


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mano_hand_model = StandaloneMANOModel("data", device=device)

    global_xfrom = torch.zeros(1, 6, device=device)
    betas = torch.zeros(1, 10, device=device)
    hand_pose = torch.zeros(1, 15, device=device)

    vertices_left, _ = mano_hand_model.forward_kinematics(
        betas, hand_pose, global_xfrom, torch.tensor([False], device=device)
    )
    vertices_left = vertices_left[0].cpu().detach().numpy()
    faces_left = mano_hand_model.mano_layer_left.faces

    vertices_right, _ = mano_hand_model.forward_kinematics(
        betas, hand_pose, global_xfrom, torch.tensor([True], device=device)
    )
    vertices_right = vertices_right[0].cpu().detach().numpy()
    faces_right = mano_hand_model.mano_layer_right.faces

    vis_gui = TwoHandCollisionGUI(
        vertices_left,
        faces_left,
        vertices_right,
        faces_right,
        trimesh.Trimesh(vertices=vertices_left, faces=faces_left),
        trimesh.Trimesh(vertices=vertices_right, faces=faces_right),
        mano_hand_model,
        param_data_path="data/param_data.npy",
    )
    vis_gui.run()

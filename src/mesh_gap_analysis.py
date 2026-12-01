import os
import pickle
import sys
import types
import matplotlib.pyplot as plt
import numpy as np
import scipy.spatial.transform as spt
import torch
import trimesh


class _ChumpyStub:
    """Stub class that absorbs any pickled chumpy objects in Python 3.10–3.12."""
    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)
        elif isinstance(state, (list, tuple)) and len(state) > 1 and isinstance(state[1], dict):
            self.__dict__.update(state[1])

    def __array__(self, dtype=None):
        arr = getattr(self, "x", np.zeros((778, 3)))
        return np.asarray(arr, dtype=dtype)


class _MANOUnpickler(pickle.Unpickler):
    """Custom unpickler that redirects all chumpy.* and legacy scipy classes safely."""
    def find_class(self, module: str, name: str):
        if module.startswith("chumpy"):
            return _ChumpyStub
        if module == "scipy.sparse.csc":
            module = "scipy.sparse"
        return super().find_class(module, name)


class StandaloneMANOModel:
    """
    Loads MANO_LEFT.pkl and MANO_RIGHT.pkl from data/ without requiring chumpy
    and provides the exact forward_kinematics interface used by TwoHandCollisionGUI.
    """
    def __init__(self, mano_dir: str, device: torch.device):
        self.device = device

        left_path = os.path.join(mano_dir, "MANO_LEFT.pkl")
        right_path = os.path.join(mano_dir, "MANO_RIGHT.pkl")

        with open(left_path, "rb") as f:
            left_data = _MANOUnpickler(f, encoding="latin1").load()
        with open(right_path, "rb") as f:
            right_data = _MANOUnpickler(f, encoding="latin1").load()

        v_left_raw = left_data["v_template"]
        v_right_raw = right_data["v_template"]
        self.v_left = np.asarray(getattr(v_left_raw, "x", v_left_raw), dtype=np.float32)
        self.v_right = np.asarray(getattr(v_right_raw, "x", v_right_raw), dtype=np.float32)

        # Offset left and right hands slightly along X so they appear face-to-face as in the slides
        self.v_left = self.v_left + np.array([-0.11, 0.0, 0.0], dtype=np.float32)
        self.v_right = self.v_right + np.array([0.11, 0.0, 0.0], dtype=np.float32)

        self.f_left = np.asarray(left_data["f"], dtype=np.int32)
        self.f_right = np.asarray(right_data["f"], dtype=np.int32)

        self.mano_layer_left = types.SimpleNamespace(
            faces=self.f_left,
            v_template=torch.tensor(self.v_left, device=self.device)
        )
        self.mano_layer_right = types.SimpleNamespace(
            faces=self.f_right,
            v_template=torch.tensor(self.v_right, device=self.device)
        )

    def forward_kinematics(self, shape_params, joint_angles, global_xfrom, is_right_hand):
        is_right = bool(is_right_hand[0].item())
        base_verts = self.v_right.copy() if is_right else self.v_left.copy()

        xform_np = global_xfrom[0].cpu().detach().numpy()
        rot_euler = xform_np[:3]
        trans = xform_np[3:6]

        if np.linalg.norm(rot_euler) > 1e-8:
            center = np.mean(base_verts, axis=0)
            R = spt.Rotation.from_euler("xyz", rot_euler).as_matrix().astype(np.float32)
            base_verts = (base_verts - center) @ R.T + center
        base_verts = base_verts + trans

        verts_t = torch.tensor(base_verts, dtype=torch.float32, device=self.device).unsqueeze(0)
        return verts_t, None


def axis_angle_to_matrix(axis_angle: torch.Tensor) -> torch.Tensor:
    """Vectorized conversion from axis-angle (B, 3) to rotation matrices (B, 3, 3)."""
    angles = torch.norm(axis_angle, dim=-1, keepdim=True)
    safe_angles = torch.where(angles > 1e-8, angles, torch.ones_like(angles))
    axes = axis_angle / safe_angles
    x, y, z = axes[..., 0], axes[..., 1], axes[..., 2]
    zeros = torch.zeros_like(x)
    K = torch.stack([
        zeros, -z, y,
        z, zeros, -x,
        -y, x, zeros
    ], dim=-1).reshape(-1, 3, 3)
    I = torch.eye(3, device=axis_angle.device, dtype=axis_angle.dtype).unsqueeze(0).expand(axis_angle.shape[0], -1, -1)
    sin_a = torch.sin(angles).unsqueeze(-1)
    cos_a = torch.cos(angles).unsqueeze(-1)
    R = I + sin_a * K + (1.0 - cos_a) * torch.bmm(K, K)
    return torch.where((angles > 1e-8).unsqueeze(-1), R, I)


class ArM:
    def to(self, device):
        return self

    def __init__(self, n_theta=50, n_z=12):
        self.n_theta = n_theta
        self.n_z = n_z
        self.faces = self.create_faces()

    def generate_segment(self, r1, r2, h, roffsets=None, rheights=None):
        batch_size = r1.shape[0]
        if roffsets is None:
            roffsets = torch.zeros((batch_size, self.n_z), dtype=torch.float32, device=r1.device)
        if rheights is None:
            rheights = torch.linspace(0, 1, self.n_z, dtype=torch.float32, device=r1.device).unsqueeze(0).repeat(batch_size, 1)

        rheights_scaled = rheights * h
        linear_radii = torch.linspace(0, 1, self.n_z, dtype=torch.float32, device=r1.device).unsqueeze(0).repeat(batch_size, 1)
        linear_radii = r1 + (r2 - r1) * linear_radii
        radii_with_offsets = linear_radii + roffsets

        theta = torch.linspace(0, 2 * torch.pi, self.n_theta, dtype=torch.float32, device=r1.device)
        theta_grid = theta.unsqueeze(0).repeat(batch_size, 1)
        z = rheights_scaled

        radii_grid = radii_with_offsets.unsqueeze(1).repeat(1, self.n_theta, 1)
        x = radii_grid * torch.cos(theta_grid.unsqueeze(2))
        y = radii_grid * torch.sin(theta_grid.unsqueeze(2))
        z_grid = z.unsqueeze(1).repeat(1, self.n_theta, 1)

        points = torch.stack([x, y, z_grid], dim=-1).reshape(batch_size, -1, 3)

        top_centers = torch.stack([
            torch.zeros(batch_size, 1, dtype=torch.float32, device=r1.device),
            torch.zeros(batch_size, 1, dtype=torch.float32, device=r1.device),
            h
        ], dim=-1)
        bottom_centers = torch.zeros((batch_size, 1, 3), dtype=torch.float32, device=r1.device)
        mid_z = h / 2
        midpoints = torch.stack([
            torch.zeros(batch_size, 1, dtype=torch.float32, device=r1.device),
            torch.zeros(batch_size, 1, dtype=torch.float32, device=r1.device),
            mid_z
        ], dim=-1)

        points = torch.cat([points, top_centers, bottom_centers, midpoints], dim=1)
        self.top_center_idx = points.shape[1] - 3
        self.bottom_center_idx = points.shape[1] - 2
        self.mid_center_idx = points.shape[1] - 1
        return points

    def __call__(self, r1, r2, h, roffsets=None, rheights=None, R_axis=None, T=None, return_params=False):
        batch_size = r1.size(0)
        points = self.generate_segment(r1, r2, h, roffsets=roffsets, rheights=rheights)
        z = points[:, :, 2]

        if T is None:
            T = torch.zeros(batch_size, 3, dtype=torch.float32, device=r1.device)
        if R_axis is None:
            R_axis = torch.zeros(batch_size, 3, dtype=torch.float32, device=r1.device)

        rotation_matrices = axis_angle_to_matrix(R_axis)
        midpoints_z = (z.max(dim=1).values + z.min(dim=1).values) / 2
        midpoints = torch.stack([
            torch.zeros(batch_size, dtype=torch.float32, device=r1.device),
            torch.zeros(batch_size, dtype=torch.float32, device=r1.device),
            midpoints_z
        ], dim=1)

        points_translated = points - midpoints.unsqueeze(1)
        rotated_points = torch.bmm(points_translated, rotation_matrices.transpose(1, 2))
        transformed_points = rotated_points + midpoints.unsqueeze(1) + T.unsqueeze(1)

        transformed_joints = torch.stack([
            transformed_points[:, self.top_center_idx, :],
            transformed_points[:, self.mid_center_idx, :],
            transformed_points[:, self.bottom_center_idx, :],
        ], dim=1)
        transformed_points = transformed_points[:, :-1, :]

        if return_params:
            return transformed_points, transformed_joints, {
                "r1": r1, "r2": r2, "h": h, "roffsets": roffsets,
                "R_axis": R_axis, "T": T, "midpoints": midpoints,
            }
        return transformed_points, transformed_joints

    def create_faces(self):
        faces = []
        for i in range(self.n_theta - 1):
            for j in range(self.n_z - 1):
                p1 = i * self.n_z + j
                p2 = (i + 1) * self.n_z + j
                p3 = i * self.n_z + (j + 1)
                p4 = (i + 1) * self.n_z + (j + 1)
                faces.append([p1, p2, p3])
                faces.append([p2, p4, p3])

        top_center_idx = self.n_theta * self.n_z
        bottom_center_idx = top_center_idx + 1

        for i in range(self.n_theta - 1):
            p1 = (i + 1) * self.n_z - 1
            p2 = (i + 2) * self.n_z - 1 if (i + 2) * self.n_z - 1 < self.n_theta * self.n_z else self.n_z - 1
            faces.append([p1, p2, top_center_idx])

        for i in range(self.n_theta - 1):
            p1 = i * self.n_z
            p2 = (i + 1) * self.n_z if (i + 1) * self.n_z < self.n_theta * self.n_z else 0
            faces.append([bottom_center_idx, p2, p1])

        return np.array(faces)

    def get_lower_vertex_indices(self):
        lower_indices = np.arange(0, (self.n_theta - 1) * self.n_z, self.n_z)
        return np.append(lower_indices, self.n_theta * self.n_z + 1)

    def get_upper_vertex_indices(self):
        upper_indices = np.arange(self.n_z - 1, (self.n_theta - 1) * self.n_z, self.n_z)
        return np.append(upper_indices, self.n_theta * self.n_z)


class ArMPCA(ArM):
    def __init__(self, model_file, n_components=5):
        param_data = np.load(model_file, allow_pickle=True).item()
        pca_components = torch.tensor(param_data["pca_components"], dtype=torch.float32)[:n_components]
        pca_mean = torch.tensor(param_data["pca_mean"], dtype=torch.float32)
        scaler_mean = torch.tensor(param_data["scaler_mean"], dtype=torch.float32)
        scaler_scale = torch.tensor(param_data["scaler_scale"], dtype=torch.float32)

        self.W_fused = pca_components * scaler_scale
        self.W_fused.requires_grad = False
        self.b_fused = pca_mean * scaler_scale + scaler_mean
        self.b_fused.requires_grad = False

        self.n_components = n_components
        self.n_theta = int(param_data["arm_n_theta"])
        self.n_z = int(param_data["arm_n_z"])
        super().__init__(self.n_theta, self.n_z)

    def to(self, device):
        self.W_fused = self.W_fused.to(device)
        self.b_fused = self.b_fused.to(device)
        return self

    def pca_to_params(self, pca_values):
        params = torch.matmul(pca_values, self.W_fused) + self.b_fused
        r1 = params[:, 0].unsqueeze(1)
        r2 = params[:, 1].unsqueeze(1)
        h = params[:, 2].unsqueeze(1)
        roffsets = params[:, 3:]
        return r1, r2, h, roffsets

    def __call__(self, pca_values, R_axis=None, T=None, return_params=False):
        r1, r2, h, roffsets = self.pca_to_params(pca_values)
        return super().__call__(r1, r2, h, roffsets, R_axis=R_axis, T=T, return_params=return_params)


def calculate_tangential_radii_numpy(vertices, faces):
    """Calculates the tangential radius for each vertex on a single mesh using NumPy."""
    N = vertices.shape[0]
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    edges = mesh.edges_unique
    edge_lengths = mesh.edges_unique_length

    radii = np.zeros(N)
    counts = np.zeros(N)

    np.add.at(radii, edges.flatten(), np.repeat(edge_lengths, 2))
    np.add.at(counts, edges.flatten(), 1)

    average_edge_length = radii / (counts + 1e-8)
    return 0.7 * average_edge_length


def verify_arm_edge_gaps(param_data_path="data/param_data.npy"):
    """Finds the longest edge on the ArMPCA arm mesh and calculates the uncovered gap."""
    print("--- Verifying Arm Proxy Gaps via Longest Edge ---")
    device = "cpu"
    arm_model = ArMPCA(model_file=param_data_path, n_components=5).to(device)
    base_arm_verts_t, _ = arm_model(
        pca_values=torch.zeros(1, 5, device=device),
        R_axis=torch.zeros(1, 3, device=device),
        T=torch.zeros(1, 3, device=device),
    )
    vertices = base_arm_verts_t.squeeze(0).cpu().numpy()
    faces = arm_model.faces
    return verify_mesh_edge_gaps(vertices, faces)


def verify_mesh_edge_gaps(vertices, faces, threshold_mm=10.0):
    proxy_radii = calculate_tangential_radii_numpy(vertices, faces)
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    edge_lengths = mesh.edges_unique_length
    edges = mesh.edges_unique

    longest_edge_idx = int(np.argmax(edge_lengths))
    max_edge_length = float(edge_lengths[longest_edge_idx])
    v1_idx, v2_idx = int(edges[longest_edge_idx][0]), int(edges[longest_edge_idx][1])

    radius1 = float(proxy_radii[v1_idx])
    radius2 = float(proxy_radii[v2_idx])
    uncovered_gap = max(0.0, max_edge_length - radius1 - radius2)

    max_edge_length_mm = max_edge_length * 1000.0
    uncovered_gap_mm = uncovered_gap * 1000.0

    print("\n--- Results (in millimeters) ---")
    print(f"Longest edge length found: {max_edge_length_mm:.2f} mm")
    print(f"Uncovered gap on this longest edge: {uncovered_gap_mm:.2f} mm")

    if uncovered_gap_mm > threshold_mm:
        print(f"\n[ATTENTION] The maximum uncovered gap ({uncovered_gap_mm:.2f} mm) is GREATER than the {threshold_mm} mm threshold.")
    else:
        print(f"\n[OK] The maximum uncovered gap ({uncovered_gap_mm:.2f} mm) is WITHIN the {threshold_mm} mm threshold.")

    return vertices, faces, [v1_idx, v2_idx], proxy_radii, uncovered_gap_mm


def precompute_intermediate_faces(mano_model, k=200, output_path="output/mano_intermediate_faces.npy"):
    template_verts_tensor = mano_model.mano_layer_left.v_template
    template_verts = template_verts_tensor.cpu().numpy()
    template_faces = mano_model.mano_layer_left.faces.astype(np.int32)

    mesh = trimesh.Trimesh(vertices=template_verts, faces=template_faces, process=False)
    face_areas = mesh.area_faces
    sorted_face_indices = np.argsort(face_areas)[::-1]
    top_k_face_indices = sorted_face_indices[:k]
    top_k_vertex_indices = template_faces[top_k_face_indices]

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    np.save(output_path, top_k_vertex_indices)
    return top_k_vertex_indices

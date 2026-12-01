import math
import numpy as np
import torch
import trimesh
from torch.func import vmap

try:
    from torch_scatter import scatter_add, scatter_max
except ImportError:
    def scatter_add(src: torch.Tensor, index: torch.Tensor, dim: int = -1, dim_size: int | None = None) -> torch.Tensor:
        size = list(src.shape)
        if dim_size is not None:
            size[dim] = dim_size
        out = torch.zeros(size, dtype=src.dtype, device=src.device)
        return out.scatter_add_(dim, index, src)

    def scatter_max(src: torch.Tensor, index: torch.Tensor, dim: int = -1, dim_size: int | None = None):
        size = list(src.shape)
        if dim_size is not None:
            size[dim] = dim_size
        out = torch.zeros(size, dtype=src.dtype, device=src.device)
        out.scatter_reduce_(dim, index, src, reduce="amax", include_self=False)
        return out, None


def compute_vertex_normals(vertices: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    """
    Compute per-vertex normals given either a BATCH of vertices (B, N, 3) or single (N, 3)
    and a static faces tensor (F, 3). Uses 1e-12 epsilon for meter-scale MANO meshes.
    """
    device = vertices.device
    if isinstance(faces, np.ndarray):
        faces = torch.tensor(faces, dtype=torch.long, device=device)
    else:
        faces = faces.to(device)

    if vertices.dim() == 2:
        v1 = vertices[faces[:, 0]]
        v2 = vertices[faces[:, 1]]
        v3 = vertices[faces[:, 2]]
        face_normals = torch.cross(v2 - v1, v3 - v1, dim=1)
        normals = torch.zeros_like(vertices)
        indices = faces.flatten()
        expanded_face_normals = face_normals.repeat_interleave(3, dim=0)
        normals = normals.index_add(0, indices, expanded_face_normals)
        normals = normals / (torch.norm(normals, dim=1, keepdim=True) + 1e-12)
        return normals

    B, N, _ = vertices.shape
    face_verts = vertices[:, faces]
    v1 = face_verts[:, :, 0, :]
    v2 = face_verts[:, :, 1, :]
    v3 = face_verts[:, :, 2, :]

    face_normals = torch.cross(v2 - v1, v3 - v1, dim=2)
    normals = torch.zeros_like(vertices)

    for i in range(B):
        normals[i] = normals[i].index_add(
            0,
            faces.flatten(),
            face_normals[i].repeat_interleave(3, dim=0)
        )

    normals = normals / (torch.norm(normals, dim=2, keepdim=True) + 1e-12)
    return normals


def compute_vertex_normals_(vertices: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    v1 = vertices[faces[:, 0]]
    v2 = vertices[faces[:, 1]]
    v3 = vertices[faces[:, 2]]
    face_normals = torch.cross(v2 - v1, v3 - v1, dim=1)
    normals = torch.zeros_like(vertices)
    indices = faces[:, [0, 1, 2]].reshape(-1)
    normals = normals.index_add(0, indices, face_normals.repeat(3, 1))
    normals = normals / (torch.norm(normals, dim=1, keepdim=True) + 1e-12)
    return normals


def create_vertex_gaussians_torch(vertices_t: torch.Tensor, faces):
    B, N, _ = vertices_t.shape
    device = vertices_t.device
    if isinstance(faces, np.ndarray):
        faces = faces.astype(np.int64)
    faces_t = torch.tensor(faces, dtype=torch.long, device=device)

    def single_instance(vertices_single):
        edges1 = faces_t[:, [0, 1]]
        edges2 = faces_t[:, [1, 2]]
        edges3 = faces_t[:, [2, 0]]
        edges = torch.cat([edges1, edges2, edges3], dim=0)
        E = edges.shape[0]
        v1_edge = vertices_single[edges[:, 0]]
        v2_edge = vertices_single[edges[:, 1]]
        edge_dists = torch.norm(v1_edge - v2_edge, dim=1)
        indices = edges.flatten()
        values = edge_dists.repeat(2)
        ones = torch.ones(2 * E, device=device)
        sum_dist = torch.zeros(N, device=device).index_add(0, indices, values)
        count = torch.zeros(N, device=device).index_add(0, indices, ones)
        vertex_avg = sum_dist / (count + 1e-6)
        radii = 0.5 * vertex_avg
        normals = compute_vertex_normals_(vertices_single, faces_t)
        offset_factor = 0.5
        adjusted_centers = vertices_single - offset_factor * radii.unsqueeze(1) * normals
        return adjusted_centers, radii

    adjusted_centers, radii = vmap(single_instance)(vertices_t)
    return adjusted_centers, radii


def calculate_ellipsoid_parameters(
    vertices_single: torch.Tensor,
    faces_t: torch.Tensor,
    MAX_EXPECTED_SCORE: float = 2.0,
    min_r1_coeff: float = 0.2,
    max_r1_coeff: float = 1.0
):
    params = vectorized_calculate_ellipsoid_parameters(
        vertices_single.unsqueeze(0),
        faces_t,
        MAX_EXPECTED_SCORE=MAX_EXPECTED_SCORE,
        min_r1_coeff=min_r1_coeff,
        max_r1_coeff=max_r1_coeff,
    )
    return (
        params["centers"].squeeze(0),
        params["radii"].squeeze(0),
        params["orientations"].squeeze(0),
    )


def create_vertex_ellipsoids_torch(vertices_t: torch.Tensor, faces, return_normals: bool = False):
    device = vertices_t.device
    if isinstance(faces, np.ndarray):
        faces_t = torch.tensor(faces, dtype=torch.long, device=device)
    else:
        faces_t = faces.to(device)

    params = vectorized_calculate_ellipsoid_parameters(vertices_t, faces_t)
    centers = params["centers"]
    ellipsoid_params = {
        "radii": params["radii"],
        "orientations": params["orientations"],
    }

    if return_normals:
        normals = compute_vertex_normals(vertices_t, faces_t)
        return centers, ellipsoid_params, normals

    return centers, ellipsoid_params


def torch_point_ellipsoid_penetration(
    points: torch.Tensor,
    ellipsoid_centers: torch.Tensor,
    ellipsoid_radii: torch.Tensor,
    ellipsoid_orientations: torch.Tensor
) -> torch.Tensor:
    points_exp = points.unsqueeze(2)
    centers_exp = ellipsoid_centers.unsqueeze(1)
    radii_exp = ellipsoid_radii.unsqueeze(1)
    orient_exp = ellipsoid_orientations.unsqueeze(1)

    relative_points = points_exp - centers_exp
    orient_T = orient_exp.transpose(-1, -2)
    local_points = torch.matmul(orient_T, relative_points.unsqueeze(-1)).squeeze(-1)

    ellipsoid_values = torch.sum((local_points / (radii_exp + 1e-12)) ** 2, dim=3)
    penetration_scores = torch.relu(1.0 - ellipsoid_values)

    return penetration_scores


def vectorized_calculate_ellipsoid_parameters(
    vertices: torch.Tensor,
    faces: torch.Tensor,
    k_inter_indices=None,
    MAX_EXPECTED_SCORE: float = 2.0,
    min_r1_coeff: float = 0.2,
    max_r1_coeff: float = 1.0
) -> dict[str, torch.Tensor]:
    B, N, _ = vertices.shape
    device = vertices.device
    if isinstance(faces, np.ndarray):
        faces = torch.tensor(faces, dtype=torch.long, device=device)
    else:
        faces = faces.to(device)

    # --- Tangential Radius ---
    edges = torch.cat([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], dim=0)
    v1_edge = vertices[:, edges[:, 0], :]
    v2_edge = vertices[:, edges[:, 1], :]
    edge_dists = torch.norm(v1_edge - v2_edge, dim=2)

    edge_indices_flat = edges.flatten()
    sum_dist = scatter_add(
        edge_dists.repeat(1, 2),
        edge_indices_flat.expand(B, -1),
        dim=1, dim_size=N
    )

    ones_for_count = torch.ones(2 * edges.shape[0], device=device)
    neighbor_counts = scatter_add(
        ones_for_count,
        edge_indices_flat,
        dim=0, dim_size=N
    ).expand(B, -1)

    vertex_avg_edge_length = sum_dist / (neighbor_counts + 1e-6)
    r_tangent_v_all = 0.7 * vertex_avg_edge_length

    # --- Normal Radius ---
    N_v_all = compute_vertex_normals(vertices, faces)
    normals_at_v1 = N_v_all[:, edges[:, 0], :]

    e_ij = v2_edge - v1_edge
    normal_comp = torch.einsum("bei,bei->be", e_ij, normals_at_v1)

    e_ij_tangent_vec = e_ij - normal_comp.unsqueeze(-1) * normals_at_v1
    e_ij_tangent_len = torch.norm(e_ij_tangent_vec, dim=2)
    curvature_scores = torch.abs(normal_comp) / (e_ij_tangent_len + 1e-12)

    v_indices_for_scatter = edges[:, 0].expand(B, -1)
    max_curvatures_per_vertex, _ = scatter_max(
        curvature_scores, v_indices_for_scatter, dim=1, dim_size=N
    )

    norm_curvature_score_v = torch.clamp(max_curvatures_per_vertex / MAX_EXPECTED_SCORE, 0.0, 1.0)
    r1_factor_v = min_r1_coeff + norm_curvature_score_v * (max_r1_coeff - min_r1_coeff)
    r1_v_all = r1_factor_v * r_tangent_v_all

    # --- Orientation Matrix ---
    ref_vec_z = torch.tensor([0.0, 0.0, 1.0], device=device).expand(B, N, -1)
    ref_vec_x = torch.tensor([1.0, 0.0, 0.0], device=device).expand(B, N, -1)

    T1_v_unnorm = torch.cross(N_v_all, ref_vec_z, dim=2)
    is_parallel = torch.norm(T1_v_unnorm, dim=2) < 1e-6
    T1_parallel_case = torch.cross(N_v_all, ref_vec_x, dim=2)

    T1_v_unnorm = torch.where(is_parallel.unsqueeze(-1), T1_parallel_case, T1_v_unnorm)
    T1_v = T1_v_unnorm / (torch.norm(T1_v_unnorm, dim=2, keepdim=True) + 1e-12)
    T2_v = torch.cross(N_v_all, T1_v, dim=2)
    T2_v = T2_v / (torch.norm(T2_v, dim=2, keepdim=True) + 1e-12)

    OM_v_all = torch.stack([T1_v, T2_v, N_v_all], dim=3)

    # --- Ellipsoid centers & Radius vectors ---
    C_ev_all = vertices - 0.9 * r1_v_all.unsqueeze(-1) * N_v_all
    R_v_all = torch.stack([r_tangent_v_all, r_tangent_v_all, r1_v_all], dim=2)

    return {
        "centers": C_ev_all,
        "radii": R_v_all,
        "orientations": OM_v_all,
        "curvatures": norm_curvature_score_v,
    }


def compute_gaussian_overlap(active_mu, active_sigma, vertex_mu, vertex_sigma):
    if active_sigma.dim() == 1:
        active_sigma = active_sigma.unsqueeze(1)
    B, N, _ = vertex_mu.shape
    active_mu_exp = active_mu.unsqueeze(1).expand(B, N, 3)
    active_sigma_exp = active_sigma.expand(B, N)
    sigma_sum_sq = active_sigma_exp**2 + vertex_sigma**2
    diff = active_mu_exp - vertex_mu
    squared_norm = torch.sum(diff**2, dim=2)
    exponent = -0.5 * squared_norm / (sigma_sum_sq + 1e-8)
    coeff = (2 * math.pi) ** (-1.5) * sigma_sum_sq ** (-1.5)
    return coeff * torch.exp(exponent)


def compute_pairwise_gaussian_overlap(centers_A, radii_A, centers_B, radii_B):
    sigma_sum_sq = radii_A.unsqueeze(2) ** 2 + radii_B.unsqueeze(1) ** 2
    diff = centers_A.unsqueeze(2) - centers_B.unsqueeze(1)
    squared_norm = torch.sum(diff**2, dim=3)
    exponent = -0.5 * squared_norm / (sigma_sum_sq + 1e-8)
    coeff = (2 * math.pi) ** (-1.5) * torch.pow(sigma_sum_sq + 1e-8, -1.5)
    return coeff * torch.exp(exponent.clamp(min=-50))


def compute_pairwise_signed_distance(centers_A, radii_A, centers_B, radii_B):
    diff = centers_A.unsqueeze(2) - centers_B.unsqueeze(1)
    dist_centers = diff.norm(dim=3)
    sum_of_radii = radii_A.unsqueeze(2) + radii_B.unsqueeze(1)
    return dist_centers - sum_of_radii


def compute_collision_penalty(centers_A, radii_A, centers_B, radii_B, alpha=1000):
    sd = compute_pairwise_signed_distance(centers_A, radii_A, centers_B, radii_B)
    penetration = torch.relu(-sd)
    return 1.0 - torch.exp(-alpha * penetration)


def point_inside_ellipsoid(point, center, radii, orientation):
    relative_point = point - center
    local_point = orientation.T @ relative_point
    ellipsoid_value = float(np.sum((local_point / (radii + 1e-12)) ** 2))

    if ellipsoid_value <= 1.0:
        return True, 1.0 - ellipsoid_value
    return False, 0.0


def create_interpolated_proxies(vertices, faces, area_threshold_factor=1.5):
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    triangle_areas = mesh.area_faces
    triangle_normals = mesh.face_normals

    average_area = np.mean(triangle_areas)
    area_threshold = average_area * area_threshold_factor
    large_triangle_indices = np.where(triangle_areas > area_threshold)[0]

    if len(large_triangle_indices) == 0:
        return np.array([]), np.array([]), np.array([])

    large_triangle_centers = mesh.triangles_center[large_triangle_indices]
    large_triangle_normals = triangle_normals[large_triangle_indices]
    large_triangle_areas = triangle_areas[large_triangle_indices]
    spheroid_radii = np.sqrt(large_triangle_areas / np.pi)

    print(f"Found {len(large_triangle_centers)} large triangles to fill.")
    return large_triangle_centers, large_triangle_normals, spheroid_radii


def get_rotation_matrix(v_from, v_to):
    v_from = v_from / (np.linalg.norm(v_from) + 1e-8)
    v_to = v_to / (np.linalg.norm(v_to) + 1e-8)

    axis = np.cross(v_from, v_to)
    axis_norm = np.linalg.norm(axis)
    angle = np.arccos(np.clip(np.dot(v_from, v_to), -1.0, 1.0))

    if axis_norm < 1e-8:
        if np.allclose(v_from, v_to):
            return np.eye(3)
        perp_axis = np.array([1.0, 0.0, 0.0])
        if np.allclose(np.abs(v_from), perp_axis):
            perp_axis = np.array([0.0, 1.0, 0.0])
        axis = np.cross(v_from, perp_axis)
        axis = axis / (np.linalg.norm(axis) + 1e-8)
        angle = np.pi
    else:
        axis = axis / axis_norm

    K = np.array([
        [0, -axis[2], axis[1]],
        [axis[2], 0, -axis[0]],
        [-axis[1], axis[0], 0]
    ])
    R = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * np.dot(K, K)
    return R

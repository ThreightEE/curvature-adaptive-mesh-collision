import unittest
import numpy as np
import torch

from src.differentiable_collision import (
    compute_vertex_normals,
    point_inside_ellipsoid,
    torch_point_ellipsoid_penetration,
    vectorized_calculate_ellipsoid_parameters,
)
from src.mesh_gap_analysis import StandaloneMANOModel, verify_arm_edge_gaps


class TestDifferentiableCollisionMath(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = torch.device("cpu")
        cls.mano = StandaloneMANOModel("data", device=cls.device)
        cls.verts = torch.tensor(cls.mano.v_left, dtype=torch.float32).unsqueeze(0)
        cls.faces = torch.tensor(cls.mano.f_left, dtype=torch.long)

    def test_mano_mesh_dimensions(self):
        """Verify MANO hand template has 778 vertices and 1538 faces."""
        self.assertEqual(self.verts.shape, (1, 778, 3))
        self.assertEqual(self.faces.shape, (1538, 3))

    def test_unit_vertex_normals(self):
        """Verify all 778 computed MANO vertex normals have unit L2 norm (= 1.0)."""
        normals = compute_vertex_normals(self.verts, self.faces)
        norms = torch.norm(normals, dim=2)
        self.assertTrue(torch.allclose(norms, torch.ones_like(norms), atol=1e-4))

    def test_orthonormal_orientation_matrices(self):
        """Verify every ellipsoid orientation matrix O_i satisfies O_i^T @ O_i = I."""
        params = vectorized_calculate_ellipsoid_parameters(self.verts, self.faces)
        O = params["orientations"].squeeze(0)  # (778, 3, 3)
        identity = torch.eye(3).unsqueeze(0).expand(O.shape[0], -1, -1)
        O_T_O = torch.bmm(O.transpose(1, 2), O)
        self.assertTrue(torch.allclose(O_T_O, identity, atol=1e-4))

    def test_penetration_score_bounds_and_consistency(self):
        """Verify vectorized PyTorch penetration matches single-point NumPy evaluation."""
        params = vectorized_calculate_ellipsoid_parameters(self.verts, self.faces)
        centers = params["centers"]
        radii = params["radii"]
        orients = params["orientations"]

        scores_at_center = torch_point_ellipsoid_penetration(centers, centers, radii, orients)
        diag_scores = torch.diagonal(scores_at_center.squeeze(0))
        self.assertTrue(torch.allclose(diag_scores, torch.ones_like(diag_scores), atol=1e-5))

        is_in, score_np = point_inside_ellipsoid(
            centers[0, 0].numpy(), centers[0, 0].numpy(), radii[0, 0].numpy(), orients[0, 0].numpy()
        )
        self.assertTrue(is_in)
        self.assertAlmostEqual(score_np, 1.0, places=5)

    def test_arm_pca_edge_gap_verification(self):
        """Verify ArMPCA 502-vertex arm mesh loads and checks longest-edge proxy coverage."""
        verts, faces, edge_pair, radii, gap_mm = verify_arm_edge_gaps("data/param_data.npy")
        self.assertEqual(verts.shape[0], 502)
        self.assertEqual(len(edge_pair), 2)
        self.assertGreaterEqual(gap_mm, 0.0)


if __name__ == "__main__":
    unittest.main()

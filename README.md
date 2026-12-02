# Curvature-Adaptive 3D Mesh Collision & Contact Feature Extraction in PyTorch

**Author:**  
Daiana Tei

**Context:**  
Computer Vision / Deep Learning Project (RPTU Kaiserslautern & DFKI Department of Augmented Vision)

📄 **[Mathematical Formulation (docs/CVDL.pdf)](docs/CVDL.pdf)**  
📊 **[Defense Presentation Slides (docs/Presentation.pdf)](docs/Presentation.pdf)**

![Interactive 3D Hand Collision & Ellipsoid Proxy Demo](docs/demo.gif)

---

## Overview & Motivation

* **Goal:**  
  Detect physical surface contact between 3D reconstructed hands and arms in real time to classify contact gestures.
* **Why not 3D voxels or exact mesh intersection:**  
  Voxel grids and triangle-to-triangle intersection tests are too slow for real-time camera streams.
* **Problem 1 with standard spherical proxies (False Positives):**  
  Spheres placed on flat areas (palm, back of the hand) stick out far beyond the skin and trigger false collisions when hands are just close.
* **Problem 2 with standard spherical proxies (False Negatives):**  
  Large triangles leave uncovered gaps between vertices and miss real contact.
* **Solution:**  
  Replace spheres with curvature-aware 3D ellipsoids that flatten on flat skin, patch large triangles with intermediate flat spheroids, and run all collision math in parallel on the GPU using PyTorch.

---

## Features

* **Curvature-Aware Ellipsoids:**  
  Scales proxy thickness along the vertex normal using local 1-ring surface curvature ($\kappa_{ij}$). Flat areas get thin discs; knuckles and fingertips get spheres.
* **Vectorized Neighborhoods:**  
  Computes area-weighted vertex normals and mean neighbor edge lengths in parallel on the GPU without Python loops.
* **Automated Gap Patching:**  
  Finds uncovered gaps on the longest mesh edges and patches large triangles ($A_j > 1.5 \bar{A}$, ~351 faces per hand) with flat centroid spheroids using Rodrigues' rotation formula.
* **PCA Wrist-to-Forearm Stitching:**  
  Aligns 502-vertex parametric forearm meshes (`ArMPCA`) to the 778-vertex MANO hand wrists using PCA covariance eigenvectors.
* **Batched Penetration Scoring:**  
  Tests $M$ source points against $P$ target ellipsoids across batch size $B$ in one `(B, M, P, 3)` tensor operation.
* **Broad-Phase Culling:**  
  Skips $>99.9\%$ of non-colliding pairs (`572,224 / 572,481` checks culled) using squared radius bounds before matrix rotations.
* **Interactive 3D GUI:**  
  Renders meshes at 60 FPS in Open3D, translates the right hand with mouse drag (`[G]`), highlights collisions (`[C]`), shows culling stats (`[V]`), and plots edge gaps (`[A]`).
* **Python 3.10–3.12 MANO Loader:**  
  Loads `MANO_LEFT.pkl` and `MANO_RIGHT.pkl` directly through a custom unpickler without requiring the broken `chumpy` library.

---

## Tech Stack

* **Languages:**  
  Python 3.10 – 3.12
* **Deep Learning & GPU Compute:**  
  PyTorch 2.0+, torch-scatter
* **3D Rendering & GUI:**  
  Open3D, Matplotlib
* **3D Geometry & Scientific Computing:**  
  Trimesh, NumPy, SciPy
* **Testing:**  
  unittest, pytest

---

## Architecture

### End-to-End Execution Pipeline

```mermaid
flowchart TB
    M1["MANO Left & Right Hands\n(778 Vertices, 1538 Faces)"] --> W1["PCA Wrist-to-Arm Alignment"]
    M2["ArMPCA Parametric Forearms\n(502 Vertices, 5 PCA Components)"] --> W1

    W1 --> N1["Area-Weighted Vertex Normals N_i\n& 1-Ring Tangential Radius r_tangent,i"]
    N1 --> C1["Local Surface Curvature Score kappa_i\n& Normal Radius r_normal,i"]
    C1 --> O1["Orthonormal Frame O_i in SO(3)\n& Inward Center Offset c_i"]

    W1 --> G1["Longest Edge Uncovered Gap Check\ng = max(0, L_max - r1 - r2)"]
    G1 --> D1["Large Face Detection (Area > 1.5 * Mean)\n351 Flat Centroid Spheroids (Rodrigues R)"]

    O1 --> B1["Broad-Phase Bounding-Sphere Culling\nCulled 572,224 / 572,481 pairs (99.95%)"]
    D1 --> B1

    B1 --> P1["4D Tensor Broadcasting (B, M, P, 3)\np_local = O_j^T (p_i - c_j)"]
    P1 --> S1["Differentiable Quadric Penetration Score\nS(p_i, E_j) = ReLU(1 - sum(p_local / r_j)^2)"]
    S1 --> F1["Sparse Contact Feature Vector & Red 3D Highlight\n{(i, j*, S_max,i) | S_max,i > 1e-6}"]
```

---

### UML Module & Class Diagram

```mermaid
classDiagram
    direction TB

    class TwoHandCollisionGUI {
        <<demo_pipeline.py>>
        +StandaloneMANOModel mano_model
        +ArMPCA arm_model
        +ndarray vertices_left
        +ndarray vertices_right
        +List right_ellipsoids
        +List left_intermediate_proxy_params
        +bool move_mode
        +update_all_meshes()
        +create_wrist_connections()
        +compute_hand_ellipsoid_proxies()
        +compute_arm_ellipsoid_proxies()
        +compute_all_proxies()
        +translate_right_side_fast(delta)
        +compute_and_color_overlap()
        +compute_and_color_intermediate_overlap(vis)
        +analyze_arm_proxy_coverage()
        +run()
    }

    class StandaloneMANOModel {
        <<src/mesh_gap_analysis.py>>
        +ndarray v_left
        +ndarray v_right
        +ndarray f_left
        +ndarray f_right
        +forward_kinematics(shape_params, joint_angles, global_xfrom, is_right_hand)
    }

    class ArMPCA {
        <<src/mesh_gap_analysis.py>>
        +int n_theta
        +int n_z
        +int n_components
        +Tensor W_fused
        +Tensor b_fused
        +ndarray faces
        +generate_segment(r1, r2, h, roffsets, rheights)
        +pca_to_params(pca_values)
        +get_lower_vertex_indices()
    }

    class DifferentiableCollisionEngine {
        <<src/differentiable_collision.py>>
        +compute_vertex_normals(vertices, faces)
        +vectorized_calculate_ellipsoid_parameters(vertices, faces)
        +torch_point_ellipsoid_penetration(points, centers, radii, orientations)
        +create_vertex_ellipsoids_torch(vertices_t, faces)
        +create_vertex_gaussians_torch(vertices_t, faces)
        +create_interpolated_proxies(vertices, faces, area_threshold_factor)
        +get_rotation_matrix(v_from, v_to)
        +point_inside_ellipsoid(point, center, radii, orientation)
    }

    class MeshGapAnalyzer {
        <<src/mesh_gap_analysis.py>>
        +calculate_tangential_radii_numpy(vertices, faces)
        +verify_arm_edge_gaps(param_data_path)
        +verify_mesh_edge_gaps(vertices, faces, threshold_mm)
        +precompute_intermediate_faces(mano_model, k, output_path)
    }

    TwoHandCollisionGUI --> StandaloneMANOModel : loads 778-vert hands
    TwoHandCollisionGUI --> ArMPCA : loads 502-vert forearms
    TwoHandCollisionGUI --> DifferentiableCollisionEngine : runs 4D GPU collision ops
    DifferentiableCollisionEngine --> MeshGapAnalyzer : shares mesh topology checks
```

---

### Geometric Data & Tensor Schema (ER Diagram)

```mermaid
erDiagram
    MANO_HAND_MESH ||--|{ VERTEX_ELLIPSOID_PROXY : "778 vertex proxies"
    MANO_HAND_MESH ||--|{ INTERMEDIATE_FACE_PROXY : "351 large-face proxies"
    MANO_HAND_MESH ||--|| ARMPCA_FOREARM_MESH : "stitched at wrist"
    ARMPCA_FOREARM_MESH ||--|{ VERTEX_ELLIPSOID_PROXY : "502 arm proxies"
    VERTEX_ELLIPSOID_PROXY }|--o{ CONTACT_FEATURE_EVENT : "tested in 4D tensor"
    INTERMEDIATE_FACE_PROXY }|--o{ CONTACT_FEATURE_EVENT : "patches surface gaps"

    MANO_HAND_MESH {
        float32_778x3 vertices
        int32_1538x3 faces
        int_16 wrist_indices
    }

    ARMPCA_FOREARM_MESH {
        float32_502x3 vertices
        float32_5 pca_values
        int32_980x3 faces
    }

    VERTEX_ELLIPSOID_PROXY {
        int proxy_id PK
        float32_3 center
        float32_3 radii
        float32_3x3 orientation
        float32 curvature_alpha
    }

    INTERMEDIATE_FACE_PROXY {
        int face_proxy_id PK
        float32_3 centroid
        float32_3 radii
        float32_3x3 orientation
    }

    CONTACT_FEATURE_EVENT {
        int left_vertex_id PK
        int right_proxy_id FK
        float32 penetration_score
    }
```

---

## Mathematical Formulation

- **Tangential Radius** $r_{\text{tangent},i}$:

$$
r_{\text{tangent},i} = \gamma \cdot \frac{1}{|\mathcal{E}_i|} \sum_{(v_i, v_j) \in \mathcal{E}_i} \lVert v_j - v_i \rVert_2, \qquad \gamma = 0.7
$$

- **Local Surface Curvature Score** $\kappa_{ij}$:

$$
\kappa_{ij} = \frac{|e_{ij} \cdot N_i|}{\lVert e_{ij} - (e_{ij} \cdot N_i)N_i \rVert_2 + \epsilon}, \qquad \alpha_i = \mathrm{clamp}\left(\frac{\max_j \kappa_{ij}}{K_{\max}}, 0, 1\right)
$$

- **Normal Radius & Inward Center Offset**:

$$
r_{\text{normal},i} = \left(\lambda_{\min} + \alpha_i(\lambda_{\max} - \lambda_{\min})\right) \cdot r_{\text{tangent},i}
$$

$$
c_i = v_i - \beta \cdot r_{\text{normal},i} \cdot N_i
$$

where $\lambda_{\min}=0.2$, $\lambda_{\max}=1.0$, $K_{\max}=2.0$, and $\beta=0.9$.

- **Point-in-Ellipsoid Penetration Score**:

$$
p_{\text{local}} = O_j^{T}(p_i - c_j)
$$

$$
S(p_i, E_j) = \max\left(0, 1 - \sum_{k=1}^{3} \left(\frac{p_{\text{local},k}}{r_{j,k}}\right)^2\right)
$$

- **Contact Feature Vector** $\mathcal{F}_t$:

$$
\mathcal{F}_t = \left\lbrace (i, j^*, S_{\max,i}) \enspace\middle|\enspace S_{\max,i} = \max_{E_j \in \mathcal{E}_{\text{tgt}}} S(p_i, E_j) > \epsilon \right\rbrace
$$

---

## Quick Start

### Installation

```bash
git clone https://github.com/ThreightEE/curvature-adaptive-mesh-collision.git
cd curvature-adaptive-mesh-collision
pip install -r requirements.txt
```

### Run Unit Tests

```bash
python3 -m unittest test_verification.py -v
```

```text
test_arm_pca_edge_gap_verification (test_verification.TestDifferentiableCollisionMath.test_arm_pca_edge_gap_verification) ... ok
test_mano_mesh_dimensions (test_verification.TestDifferentiableCollisionMath.test_mano_mesh_dimensions) ... ok
test_orthonormal_orientation_matrices (test_verification.TestDifferentiableCollisionMath.test_orthonormal_orientation_matrices) ... ok
test_penetration_score_bounds_and_consistency (test_verification.TestDifferentiableCollisionMath.test_penetration_score_bounds_and_consistency) ... ok
test_unit_vertex_normals (test_verification.TestDifferentiableCollisionMath.test_unit_vertex_normals) ... ok
----------------------------------------------------------------------
Ran 5 tests in 0.18s

OK
```

### Run Interactive GUI

```bash
python3 demo_pipeline.py
```

* **`[G]` — Camera & Move Mode:**  
  Toggles between 3D camera rotation and left-drag mouse translation of the Right Hand, Right Arm, and all 1,631 Right-side proxies at 60 FPS.
* **`[C]` — Collision Highlighting:**  
  Runs `torch_point_ellipsoid_penetration`, colors colliding proxies bright red, and prints the Contact Feature Vector in the terminal:

```text
Computed ellipsoid proxies for both hands. 778 left, 778 right
Computed ellipsoid proxies for both arms. 502 left, 502 right
Found 351 large triangles to fill.
Found 351 large triangles to fill.

Total collision events detected: 78
Contact Feature Vector (first 10 events):
Format: (Left_Vertex_ID, Right_Proxy_ID, Penetration_Score)
   1: (14  , 698 , 0.5166)
   2: (14  , 704 , 0.9728)
   3: (32  , 416 , 0.2800)
   4: (32  , 419 , 0.4482)
   5: (32  , 428 , 0.3485)
```

* **`[V]` — Intermediate Proxy Culling:**  
  Checks intermediate centroid proxies with bounding-sphere culling:

```text
Checking 351 left intermediate proxy centers against 1631 right ellipsoid targets.
Finished computing intermediate proxy penalties. Culled 572224/572481 potential checks. Performed 257 detailed checks.
```

* **`[A]` — Edge-Gap Plot:**  
  Opens a 3D Matplotlib window showing the longest edge on the `ArMPCA` forearm mesh and its uncovered gap in millimeters.

---

## Repository Structure

```text
curvature-adaptive-mesh-collision/
├── data/
│   ├── LICENSE.txt                   # Max Planck Institute MANO non-commercial license
│   ├── MANO_LEFT.pkl                 # Left hand template mesh (778 vertices, 1538 faces)
│   ├── MANO_RIGHT.pkl                # Right hand template mesh (778 vertices, 1538 faces)
│   └── param_data.npy                # PCA components for 502-vertex ArMPCA forearm mesh
├── docs/
│   ├── CVDL.pdf                      # 4-page LaTeX mathematical derivation paper
│   ├── Presentation.pdf              # 14-slide PDF export; animations are flattened to images
│   └── Presentation.pptx             # 14-slide editable source with embedded video and GIF demos
├── src/
│   ├── __init__.py
│   ├── differentiable_collision.py   # Vectorized PyTorch ellipsoid & 4D penetration engine
│   └── mesh_gap_analysis.py          # MANO/ArMPCA loaders, edge-gap analysis & precomputation
├── demo_pipeline.py                  # Interactive 60-FPS Open3D 3D GUI (TwoHandCollisionGUI)
├── test_verification.py              # Unit tests for geometric & tensor invariants
├── requirements.txt                  # Project dependencies
└── README.md                         # Documentation & architecture diagrams
```

---

## License & Acknowledgments

* **Author:**  
  Code and mathematical formulation developed by Daiana Tei at RPTU Kaiserslautern and DFKI GmbH (Department of Augmented Vision), supervised by Christen Millerdurai.
* **3D Hand Model Credit:**  
  MANO/SMPL+H 3D hand meshes (`data/MANO_LEFT.pkl`, `data/MANO_RIGHT.pkl`) are used for non-commercial scientific research and education, courtesy of the Max Planck Institute for Intelligent Systems (see [`data/LICENSE.txt`](data/LICENSE.txt); Romero et al., *"Embodied Hands: Modeling and Capturing Hands and Bodies Together"*, SIGGRAPH Asia 2017).

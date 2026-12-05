"""Analytic radiometry, projection and failure contracts for the CPU renderer."""

import json
import math

import numpy as np
import pytest

from industry_cv import GaussianCPURenderer

C0 = 0.2820947917738781
K = [[10, 0, 1], [0, 10, 1], [0, 0, 1]]
POSE = np.eye(4)


def write_model(path, rows, degree=0, binary=True):
    names = ["x", "y", "z", "opacity"] + [
        f"{p}_{i}" for p, n in [("f_dc", 3), ("scale", 3), ("rot", 4)] for i in range(n)
    ]
    names += [f"f_rest_{i}" for i in range(3 * ((degree + 1) ** 2 - 1))]
    names = sorted(names, reverse=True)  # Property order must not be assumed.
    base = dict(x=0, y=0, z=2, opacity=0, rot_0=1)
    base.update({f"scale_{i}": math.log(0.1) for i in range(3)})
    values = np.array([[dict(base, **r).get(k, 0) for k in names] for r in rows], dtype="<f4")
    fmt = "binary_little_endian" if binary else "ascii"
    header = (
        f"ply\nformat {fmt} 1.0\nelement vertex {len(rows)}\n"
        + "".join(f"property float {n}\n" for n in names)
        + "end_header\n"
    )
    body = (
        values.tobytes()
        if binary
        else ("\n".join(" ".join(map(str, row)) for row in values) + "\n").encode()
    )
    path.write_bytes(header.encode() + body)
    return path


def render(renderer, **kwargs):
    return renderer.render(camera_matrix=K, camera_to_world=POSE, image_size=(3, 3), **kwargs)


@pytest.mark.parametrize("binary", [True, False])
def test_hdr_composition_sorted_by_depth_and_input_unchanged(tmp_path, binary):
    # Near red color 2 at alpha .5, far blue color .8 at alpha .5:
    # composited center is [1, 0, .2], alpha .75, regardless of file order.
    near = dict(f_dc_0=1.5 / C0, f_dc_1=-0.5 / C0, f_dc_2=-0.5 / C0)
    far = dict(z=4, f_dc_0=-0.5 / C0, f_dc_1=-0.5 / C0, f_dc_2=0.3 / C0)
    path = write_model(tmp_path / "two.ply", [far, near], binary=binary)
    original = path.read_bytes()
    renderer = GaussianCPURenderer(path)
    frame = render(renderer)
    np.testing.assert_allclose(frame["rgb"][1, 1], [1, 0, 0.2], atol=1e-6)
    assert frame["alpha"][1, 1] == pytest.approx(0.75)
    json.dumps(frame["metadata"], allow_nan=False)
    assert frame["metadata"]["physical_twin_accepted"] is False
    assert path.read_bytes() == original
    np.testing.assert_array_equal(frame["rgb"], render(renderer)["rgb"])


def test_third_degree_odd_direction_and_explicit_truncation(tmp_path):
    path = write_model(tmp_path / "sh3.ply", [dict(f_rest_11=1)], degree=3)
    renderer = GaussianCPURenderer(path)
    # Along +z the l=3,m=0 basis equals sqrt(7/(4*pi)).
    assert render(renderer)["rgb"][1, 1, 0] == pytest.approx(
        (0.5 + math.sqrt(7 / (4 * math.pi))) * 0.5
    )
    assert render(renderer, spherical_harmonics_degree=2)["rgb"][1, 1, 0] == pytest.approx(0.25)
    reverse = np.diag([-1.0, 1.0, -1.0, 1.0])
    reverse[2, 3] = 4
    frame = renderer.render(camera_matrix=K, camera_to_world=reverse, image_size=(3, 3))
    assert frame["rgb"][1, 1, 0] == 0


def test_integer_pixel_center_and_anisotropic_quaternion(tmp_path):
    a = dict(scale_0=math.log(0.2), scale_1=math.log(0.04))
    r0 = GaussianCPURenderer(write_model(tmp_path / "a.ply", [a]))
    r90 = GaussianCPURenderer(
        write_model(tmp_path / "b.ply", [dict(a, rot_0=math.sqrt(0.5), rot_3=math.sqrt(0.5))])
    )
    f0, f90 = render(r0), render(r90)
    np.testing.assert_allclose(f0["alpha"].T, f90["alpha"], atol=1e-7)
    assert f0["alpha"][1, 2] == pytest.approx(0.5 * math.exp(-0.5 / (1 + 0.3)))
    assert f0["alpha"][2, 1] == pytest.approx(0.5 * math.exp(-0.5 / (0.04 + 0.3)))
    shifted = np.array(K, dtype=float)
    shifted[0, 2] += 0.25
    frame = r0.render(camera_matrix=shifted, camera_to_world=POSE, image_size=(3, 3))
    assert frame["alpha"][1, 1] == pytest.approx(0.5 * math.exp(-0.5 * 0.25**2 / 1.3))


def test_near_clip_empty_image_and_camera_motion(tmp_path):
    renderer = GaussianCPURenderer(write_model(tmp_path / "a.ply", [dict(z=-2)]))
    frame = render(renderer)
    assert not frame["rgb"].any() and not frame["alpha"].any()
    pose = POSE.copy()
    pose[2, 3] = -4
    frame = renderer.render(camera_matrix=K, camera_to_world=pose, image_size=(3, 3))
    assert frame["alpha"][1, 1] == pytest.approx(0.5)
    assert not renderer.render(camera_matrix=K, camera_to_world=pose, image_size=(3, 3), near=3)[
        "rgb"
    ].any()


@pytest.mark.parametrize("change", [dict(rot_0=0), dict(z=float("nan")), dict(scale_0=1000)])
def test_rejects_invalid_model(tmp_path, change):
    with pytest.raises(ValueError):
        GaussianCPURenderer(write_model(tmp_path / "bad.ply", [change]))


def test_incomplete_coefficients_and_truncated_data(tmp_path):
    path = write_model(tmp_path / "bad.ply", [{}], degree=1)
    data = path.read_bytes()
    path.write_bytes(data.replace(b"f_rest_8", b"f_rest_9"))
    with pytest.raises(ValueError, match="SH fields"):
        GaussianCPURenderer(path)
    path.write_bytes(data[:-1])
    with pytest.raises(ValueError, match="truncated"):
        GaussianCPURenderer(path)
    path.write_bytes(data)
    with pytest.raises(ValueError, match="max_gaussians"):
        GaussianCPURenderer(path, max_gaussians=False)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(spherical_harmonics_degree=True),
        dict(spherical_harmonics_degree=1),
        dict(near=2, far=1),
        dict(timeout_s=float("inf")),
    ],
)
def test_invalid_render_request(tmp_path, kwargs):
    renderer = GaussianCPURenderer(write_model(tmp_path / "a.ply", [{}]))
    with pytest.raises(ValueError):
        render(renderer, **kwargs)


def test_timeout_has_no_partial_result_and_next_call_recovers(tmp_path):
    renderer = GaussianCPURenderer(write_model(tmp_path / "a.ply", [{}]))
    with pytest.raises(TimeoutError):
        render(renderer, timeout_s=1e-12)
    assert render(renderer)["alpha"][1, 1] == pytest.approx(0.5)


def test_alpha_threshold_and_termination(tmp_path):
    # A second opaque contribution is skipped when next transmittance is tiny.
    path = write_model(tmp_path / "opaque.ply", [dict(opacity=20), dict(z=3, opacity=20)])
    frame = render(GaussianCPURenderer(path))
    assert frame["alpha"][1, 1] == pytest.approx(0.999)
    assert frame["rgb"][1, 1, 0] == pytest.approx(0.4995)
    path = write_model(tmp_path / "transparent.ply", [dict(opacity=-20)])
    assert not render(GaussianCPURenderer(path))["alpha"].any()
    with pytest.raises(ValueError, match="count"):
        GaussianCPURenderer(tmp_path / "opaque.ply", max_gaussians=1)

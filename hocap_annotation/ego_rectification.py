"""Double Sphere rectification for the ego left camera or a synchronized pair."""

from pathlib import Path

import cv2
import numpy as np
import yaml


def geometry(calibration, stereo=False):
    """Return pinhole K, rotations from rectified rays to raw cameras, baseline in m."""
    left = calibration["cam0"]
    cx, cy = left["intrinsics"][-2:]
    focal = 565.0 if stereo else 536.0
    k = np.array([[focal, 0, cx], [0, focal, cy], [0, 0, 1.0]])
    if not stereo:
        return k, [np.eye(3)], 0.0

    right = calibration["cam1"]
    if left["resolution"] != right["resolution"]:
        raise ValueError("Stereo cameras must have matching resolutions")
    transform = np.asarray(right["T_cn_cnm1"], dtype=float)
    rotation = transform[:3, :3]
    if (transform.shape != (4, 4) or not np.allclose(rotation.T @ rotation, np.eye(3))
            or not np.isclose(np.linalg.det(rotation), 1)):
        raise ValueError("Invalid left-to-right camera transform")
    center = -rotation.T @ transform[:3, 3]
    baseline = np.linalg.norm(center)
    if not np.isfinite(baseline) or baseline <= 0:
        raise ValueError("Invalid stereo baseline")
    # Align the horizontal axis with the baseline, preserving the left forward direction.
    ex = center / baseline
    ey = np.cross([0., 0., 1.], ex)
    if np.linalg.norm(ey) < 1e-8:
        raise ValueError("Cannot rectify a forward-facing baseline")
    ey /= np.linalg.norm(ey)
    axes = np.column_stack([ex, ey, np.cross(ex, ey)])
    return k, [axes, rotation @ axes], baseline


def rectification_maps(camera, k, rotation):
    """Project pinhole rays into the DS source. Keep the calibrated image size."""
    if camera["camera_model"] != "ds" or camera["distortion_model"] != "none":
        raise ValueError("Expected a Double Sphere camera without extra distortion")
    w, h = camera["resolution"]
    xi, alpha, fx, fy, cx, cy = camera["intrinsics"]
    if not (0 < alpha < 1 and fx > 0 and fy > 0):
        raise ValueError("Invalid Double Sphere intrinsics")
    v, u = np.indices((h, w), dtype=np.float32)
    pixels = np.stack([u, v, np.ones_like(u)]).reshape(3, -1)
    x, y, z = (rotation @ np.linalg.inv(k) @ pixels).reshape(3, h, w)
    z1 = z + xi * np.sqrt(x*x + y*y + z*z)
    denom = alpha * np.sqrt(x*x + y*y + z1*z1) + (1 - alpha) * z1
    if not np.all(denom > 0):
        raise ValueError("Invalid Double Sphere projection")
    mx = (fx*x / denom + cx).astype(np.float32)
    my = (fy*y / denom + cy).astype(np.float32)
    # Leave room for all four samples used by bilinear interpolation.
    if not (0 <= mx.min() and mx.max() < w-1 and 0 <= my.min() and my.max() < h-1):
        raise ValueError("Rectified view exceeds source bounds for this calibration")
    return mx, my


def paired_indices(left, right):
    """Require unambiguous, strictly ordered stereo pairs less than 5 ms apart."""
    pos = np.searchsorted(right, left)
    # Check two neighbors on each side to catch multiple matches on the same side.
    candidates = pos[:, None] + np.array([-2, -1, 0, 1])
    valid = (candidates >= 0) & (candidates < len(right))
    rows, cols = np.nonzero(valid)
    ids = candidates[rows, cols]
    keep = np.abs(left[rows] - right[ids]) < 0.005
    pairs = np.stack([rows[keep], ids[keep]])
    if pairs.shape[1] == 0 or not np.all(np.diff(pairs) > 0):
        raise ValueError("Missing or ambiguous stereo pairs")
    return pairs


def frames(path, resolution, maps, count, indices):
    """Yield selected rectified BGR frames in source order."""
    cap = cv2.VideoCapture(str(path))
    selected = set(indices)
    try:
        for i in range(count):
            ok, frame = cap.read()
            if not ok or list(frame.shape[1::-1]) != resolution:
                raise ValueError(f"Missing or wrong-sized frame {i} in {path}")
            if i in selected:
                yield cv2.remap(frame, *maps, cv2.INTER_LINEAR)
        if cap.read()[0]:
            raise ValueError(f"More frames than timestamps in {path}")
    finally:
        cap.release()


def rectify(ego, output, stereo=False):
    """Export lossless frames and calibration. Require a new output directory."""
    ego, output = Path(ego), Path(output)
    cal = yaml.safe_load((ego / "calibrations/camera-camchain.yaml").read_text())
    k, rotations, baseline = geometry(cal, stereo)
    eyes = ("left", "right") if stereo else ("left",)
    maps, times = [], []
    for i, eye in enumerate(eyes):
        camera = cal[f"cam{i}"]
        if f"/{eye}/" not in camera["rostopic"]:
            raise ValueError(f"Expected cam{i} to be {eye}")
        maps.append(rectification_maps(camera, k, rotations[i]))
        t = np.loadtxt(ego / f"timestamps/{eye}_timestamps.txt", usecols=1, ndmin=1)
        if not t.size or not np.isfinite(t).all() or not np.all(np.diff(t) > 0):
            raise ValueError(f"Invalid {eye} timestamps")
        times.append(t)
    indices = paired_indices(*times) if stereo else np.arange(len(times[0]))[None, :]
    output.mkdir(parents=True, exist_ok=False)
    for eye, mapping, t, ids in zip(eyes, maps, times, indices):
        (output / eye).mkdir()
        images = frames(ego / f"videos/{eye}.mkv", cal["cam0"]["resolution"],
                        mapping, len(t), ids)
        for n, image in enumerate(images):
            path = output / eye / f"{n:06d}.png"
            if not cv2.imwrite(str(path), image, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                raise OSError(f"Cannot write {path}")
    np.savez(output / "calibration.npz", K=k, baseline=baseline,
             left_from_rectified=rotations[0], camera_from_rectified=rotations,
             indices=indices, timestamps=[t[ids] for t, ids in zip(times, indices)])

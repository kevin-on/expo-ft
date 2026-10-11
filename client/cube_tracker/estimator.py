"""Raw, rectified BGR image -> plate-local cube pose. No devices or runtime imports.

Color segmentation followed by a fixed-size cuboid silhouette fit. The yaw is
modulo 90 degrees. Image fit quality is NOT a metric-accuracy guarantee.
"""

import time
import cv2
import numpy as np
from scipy.optimize import least_squares


def project(points, rv, tv, K):
    return cv2.projectPoints(np.asarray(points, float), rv, tv, K, None)[0].reshape(
        -1, 2
    )


def cube(p, size):
    x, y, theta = p
    c, s = np.cos(theta), np.sin(theta)
    corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float) * size / 2
    xy = corners @ np.array([[c, s], [-s, c]]) + np.array([x, y])
    # Plate axes correspond to screen-clockwise corners; negative Z is above plate.
    return np.vstack([np.c_[xy, np.zeros(4)], np.c_[xy, np.full(4, -size)]])


def edge_samples(poly, n=64):
    a = np.asarray(poly, float)
    b = np.roll(a, -1, axis=0)
    lengths = np.linalg.norm(b - a, axis=1)
    cumulative = np.r_[0, np.cumsum(lengths)]
    t = np.arange(n) * cumulative[-1] / n
    idx = np.minimum(np.searchsorted(cumulative, t, side="right") - 1, len(a) - 1)
    return a[idx] + ((t - cumulative[idx]) / np.maximum(lengths[idx], 1e-9))[
        :, None
    ] * (b[idx] - a[idx])


def distances(points, poly):
    a = np.asarray(poly, float)
    v = np.roll(a, -1, axis=0) - a
    w = points[:, None, :] - a[None, :, :]
    t = np.clip(
        np.sum(w * v[None, :, :], axis=2) / np.maximum(np.sum(v * v, axis=1), 1e-12),
        0,
        1,
    )
    return np.sqrt(
        np.min(np.sum((w - t[:, :, None] * v[None, :, :]) ** 2, axis=2), axis=1) + 1e-12
    )


def detect(im, plate):
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([4, 135, 75]), np.array([32, 255, 255]))
    # Generous ROI includes elevated cubes above the far edge, not just floor polygon.
    x0, y0 = np.floor(plate.min(axis=0) - [45, 120]).astype(int)
    x1, y1 = np.ceil(plate.max(axis=0) + [45, 30]).astype(int)
    roi = np.zeros(mask.shape, np.uint8)
    roi[max(0, y0) : y1, max(0, x0) : x1] = 255
    mask = cv2.bitwise_and(mask, roi)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Orange/brown table patches must not count as cubes: the bottom of the
    # candidate must land within the calibrated plate (8 px corner tolerance).
    def on_plate(c):
        x, y, w, h = cv2.boundingRect(c)
        return (
            cv2.pointPolygonTest(
                plate.astype("float32"), (x + w / 2.0, float(y + h - 1)), True
            )
            >= -8
        )

    contours = sorted(
        [c for c in contours if cv2.contourArea(c) > 150 and on_plate(c)],
        key=cv2.contourArea,
        reverse=True,
    )
    if not contours:
        raise ValueError("No orange candidate")
    if len(contours) > 1 and cv2.contourArea(contours[1]) > 0.25 * cv2.contourArea(
        contours[0]
    ):
        raise ValueError("Ambiguous: multiple orange candidates")
    cont = contours[0].reshape(-1, 2).astype(float)
    if (cont.min(0) <= 1).any() or (
        cont.max(0) >= np.array(im.shape[:2][::-1]) - 2
    ).any():
        raise ValueError("Cube is clipped by image boundary")
    return cont


def fit(im, cal, plate_size, cube_size):
    if list(im.shape[:2][::-1]) != cal["image_size"]:
        raise ValueError("Image resolution differs from plate calibration")
    start = time.perf_counter()
    K = np.array(cal["K"], float)
    plate = np.array(cal["plate_corners_px"], float)
    floor = (
        np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], float)
        * plate_size
        / 2
    )
    ok, rv, tv = cv2.solvePnP(floor, plate, K, None, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise ValueError("Plate pose failed")
    plane_error = np.sqrt(
        np.mean(np.sum((project(floor, rv, tv, K) - plate) ** 2, axis=1))
    )
    cont = detect(im, plate)
    observed = edge_samples(cont, 80)
    H = cv2.getPerspectiveTransform(
        plate.astype("float32"), floor[:, :2].astype("float32")
    )
    init = cv2.perspectiveTransform(
        cont.mean(axis=0).astype("float32").reshape(1, 1, 2), H
    ).ravel()

    def pred(p):
        uv = project(cube(p, cube_size), rv, tv, K)
        hull = cv2.convexHull(uv.astype("float32")).reshape(-1, 2)
        return uv, hull

    def residual(p):
        uv, hull = pred(p)
        return np.r_[distances(observed, hull), distances(edge_samples(hull, 80), cont)]

    fits = []
    for theta in np.linspace(0, np.pi / 2, 9, endpoint=False):
        r = least_squares(
            residual,
            [*np.clip(init, -plate_size / 2, plate_size / 2), theta],
            bounds=(
                [-plate_size * 0.6, -plate_size * 0.6, -np.pi],
                [plate_size * 0.6, plate_size * 0.6, 2 * np.pi],
            ),
            diff_step=1e-4,
            max_nfev=100,
        )
        fits.append(r)
    best = min(fits, key=lambda r: np.mean(r.fun**2))
    p = best.x.copy()
    p[2] %= np.pi / 2
    uv, hull = pred(p)
    bbox = np.r_[
        np.minimum(cont.min(0), hull.min(0)) - 3,
        np.maximum(cont.max(0), hull.max(0)) + 3,
    ].astype(int)
    x0, y0, x1, y1 = bbox
    shape = (y1 - y0 + 1, x1 - x0 + 1)
    a = np.zeros(shape, np.uint8)
    b = a.copy()
    cv2.fillPoly(a, [(cont - [x0, y0]).round().astype("int32")], 1)
    cv2.fillPoly(b, [(hull - [x0, y0]).round().astype("int32")], 1)
    iou = float(np.sum(a & b) / np.sum(a | b))
    res = float(np.sqrt(np.mean(best.fun**2)))
    footprint = cube(p, cube_size)[:4, :2]
    result = dict(
        x_mm=round(float(p[0]), 1),
        y_mm=round(float(p[1]), 1),
        angle_deg_mod90=round(float(np.degrees(p[2])), 1),
        silhouette_iou=round(iou, 3),
        contour_rmse_px=round(res, 2),
        plate_reprojection_rmse_px=round(float(plane_error), 2),
        elapsed_ms=round((time.perf_counter() - start) * 1000),
        status="review" if iou < 0.8 or plane_error > 4 else "fit",
        footprint_mm=footprint.tolist(),
    )
    return result, uv, cont, plate


def validate_calibration(cal):
    for key in (
        "calibration_id",
        "camera_id",
        "image_size",
        "K",
        "plate_corners_px",
        "plate_size_mm",
        "cube_size_mm",
        "accuracy_validated",
    ):
        if key not in cal:
            raise ValueError(f"Missing calibration field: {key}")
    if cal.get("robot_edge") not in ("AB", "BC", "CD", "DA"):
        raise ValueError(
            "robot_edge must identify the plate edge facing the robot: AB/BC/CD/DA"
        )
    K = np.asarray(cal["K"], dtype=float)
    corners = np.asarray(cal["plate_corners_px"], dtype=float)
    size = np.asarray(cal["image_size"], dtype=float)
    if (
        K.shape != (3, 3)
        or not np.isfinite(K).all()
        or K[0, 0] <= 0
        or K[1, 1] <= 0
        or not np.allclose(K[2], [0, 0, 1])
    ):
        raise ValueError("Invalid rectified camera matrix")
    if size.shape != (2,) or not np.isfinite(size).all() or (size <= 0).any():
        raise ValueError("Invalid image size")
    if (
        corners.shape != (4, 2)
        or not np.isfinite(corners).all()
        or (corners < 0).any()
        or (corners >= size).any()
        or not cv2.isContourConvex(corners.astype("float32"))
        or cv2.contourArea(corners.astype("float32"), oriented=True) <= 100
    ):
        raise ValueError(
            "Plate corners must be a clockwise A/B/C/D quadrilateral in image coordinates"
        )
    if (
        not 0 < cal["cube_size_mm"] < cal["plate_size_mm"]
        or not np.isfinite([cal["cube_size_mm"], cal["plate_size_mm"]]).all()
    ):
        raise ValueError("Invalid cube/plate dimensions")


def estimate(image, cal):
    validate_calibration(cal)
    result, vertices, contour, plate = fit(
        image, cal, cal["plate_size_mm"], cal["cube_size_mm"]
    )
    result.update(
        projected_vertices_px=vertices.tolist(),
        detected_contour_px=contour.tolist(),
        plate_corners_px=plate.tolist(),
        plate_size_mm=cal["plate_size_mm"],
        coordinate_frame="plate-local-camera-reference",
        mirrored=False,
        accuracy_validated=cal["accuracy_validated"],
    )
    if (np.abs(np.array(result["footprint_mm"])) > cal["plate_size_mm"] / 2).any():
        result["status"] = "review"
    return result

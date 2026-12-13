"""Raw, rectified BGR image -> plate-local cube pose. No devices or runtime imports.

Color segmentation followed by a fixed-size cuboid silhouette fit. The yaw is
modulo 90 degrees. Image fit quality is NOT a metric-accuracy guarantee.
"""

import time
import copy
import uuid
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


def plate_dimensions(cal):
    """Width/height along the raw plate axes; legacy calibrations are square."""
    return np.asarray(
        cal.get("plate_dimensions_mm", [cal.get("plate_size_mm")] * 2), float
    )


def plate_points(dimensions):
    return np.c_[
        np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float)
        * np.asarray(dimensions) / 2,
        np.zeros(4),
    ]


def convex_hull(points):
    # OpenCV finds indices in float32; keep the original float64 coordinates for
    # the optimizer's numerical derivatives.
    indices = cv2.convexHull(points.astype("float32"), returnPoints=False).ravel()
    return points[indices]


def visible_cube_hull(vertices, rv, tv, K, dimensions, wall_height):
    """Silhouette after occlusion by the camera-facing rectangular inner rim.

    A wall can occlude an interior cube only when the camera is outside that
    edge. Its top inner edge bounds the visible half-plane. This also handles
    cameras facing a plate corner (two foreground walls), with no screen-axis
    assumption. Walls are lower than the cube; the plate is flat and rectangular.
    """
    hull = convex_hull(vertices)
    if not wall_height:
        return hull
    floor = plate_points(dimensions)
    camera = -cv2.Rodrigues(np.asarray(rv))[0].T @ np.asarray(tv).ravel()
    w, h = dimensions
    front = [camera[1] < -h / 2, camera[0] > w / 2,
             camera[1] > h / 2, camera[0] < -w / 2]
    for edge, is_front in enumerate(front):
        if not is_front:
            continue
        endpoints = floor[[edge, (edge + 1) % 4]].copy()
        endpoints[:, 2] = -wall_height
        a, b = project(endpoints, rv, tv, K)
        above = endpoints.mean(0)
        above[2] -= 30
        reference = project([above], rv, tv, K)[0]
        normal = np.array([-(b - a)[1], (b - a)[0]])
        normal *= 1 if np.dot(reference - a, normal) >= 0 else -1
        signed = (hull - a) @ normal
        clipped = []
        for index, point in enumerate(hull):
            following = hull[(index + 1) % len(hull)]
            d0, d1 = signed[index], signed[(index + 1) % len(hull)]
            if d0 >= 0:
                clipped.append(point)
            if (d0 >= 0) != (d1 >= 0):
                clipped.append(point + d0 / (d0 - d1) * (following - point))
        hull = np.asarray(clipped).reshape(-1, 2)
        if len(hull) < 3:
            return hull
    return hull


def detect(im, plate, *, require_on_plate=True, saturation_min=135):
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    # Camera-specific saturation separates the orange cube from warm wood.
    # Apply the same threshold during calibration and ordinary capture.
    mask = cv2.inRange(hsv, np.array([4, saturation_min, 75]), np.array([32, 255, 255]))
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
        [
            c for c in contours
            if cv2.contourArea(c) > 150 and (not require_on_plate or on_plate(c))
        ],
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
    dimensions = np.broadcast_to(plate_size, (2,))
    floor = plate_points(dimensions)
    ok, rv, tv = cv2.solvePnP(floor, plate, K, None, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise ValueError("Plate pose failed")
    plane_error = np.sqrt(
        np.mean(np.sum((project(floor, rv, tv, K) - plate) ** 2, axis=1))
    )
    cont = detect(im, plate, saturation_min=cal.get("orange_saturation_min", 135))
    observed = edge_samples(cont, 80)
    H = cv2.getPerspectiveTransform(
        plate.astype("float32"), floor[:, :2].astype("float32")
    )
    init = cv2.perspectiveTransform(
        cont.mean(axis=0).astype("float32").reshape(1, 1, 2), H
    ).ravel()

    def pred(p):
        uv = project(cube(p, cube_size), rv, tv, K)
        hull = visible_cube_hull(
            uv, rv, tv, K, dimensions, cal.get("plate_wall_height_mm", 0)
        )
        return uv, hull

    def residual(p):
        uv, hull = pred(p)
        if len(hull) < 3:
            return np.full(160, 1e3)
        return np.r_[distances(observed, hull), distances(edge_samples(hull, 80), cont)]

    fits = []
    for theta in np.linspace(0, np.pi / 2, 9, endpoint=False):
        r = least_squares(
            residual,
            [*np.clip(init, -dimensions / 2, dimensions / 2), theta],
            bounds=(
                [*(-dimensions * 0.6), -np.pi],
                [*(dimensions * 0.6), 2 * np.pi],
            ),
            diff_step=1e-4,
            max_nfev=100,
        )
        fits.append(r)
    best = min(fits, key=lambda r: np.mean(r.fun**2))
    p = best.x.copy()
    p[2] %= np.pi / 2
    uv, hull = pred(p)
    if len(hull) < 3:
        raise ValueError("Cube is hidden behind the plate rim")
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
    dimensions = plate_dimensions(cal)
    if (
        dimensions.shape != (2,)
        or not np.isfinite(dimensions).all()
        or not np.isfinite(cal["cube_size_mm"])
        or cal["cube_size_mm"] <= 0
        or (dimensions <= cal["cube_size_mm"]).any()
    ):
        raise ValueError("Invalid cube/plate dimensions")
    wall_height = cal.get("plate_wall_height_mm", 0)
    saturation = cal.get("orange_saturation_min", 135)
    if not isinstance(saturation, int) or not 0 <= saturation <= 255:
        raise ValueError("orange_saturation_min must be an integer between 0 and 255")
    if not np.isfinite(wall_height) or not 0 <= wall_height < cal["cube_size_mm"]:
        raise ValueError("Plate wall height must be smaller than the cube")


def estimate(image, cal):
    validate_calibration(cal)
    result, vertices, contour, plate = fit(
        image, cal, plate_dimensions(cal), cal["cube_size_mm"]
    )
    result.update(
        projected_vertices_px=vertices.tolist(),
        detected_contour_px=contour.tolist(),
        plate_corners_px=plate.tolist(),
        plate_size_mm=float(max(plate_dimensions(cal))),
        plate_dimensions_mm=plate_dimensions(cal).tolist(),
        coordinate_frame="plate-local-camera-reference",
        mirrored=False,
        accuracy_validated=cal["accuracy_validated"],
    )
    if (np.abs(np.array(result["footprint_mm"])) > plate_dimensions(cal) / 2).any():
        result["status"] = "review"
    return result


def calibrate(images, cal):
    """Fit a single rectangular plate/camera from four snug 30-mm cube poses.

    Images are ordered top-left, top-right, bottom-right, bottom-left with the
    robot at the top, as in the web UI. The old plate corners initialize the
    pose and segmentation ROI only; they are not observations in the fit.
    ``calibration_plate_dimensions_mm`` optionally fixes known inner dimensions.
    Otherwise the known cube size determines both physical plate dimensions.
    """
    validate_calibration(cal)
    if len(images) != 4:
        raise ValueError("Capture all four plate corners")
    K = np.asarray(cal["K"], float)
    old_plate = np.asarray(cal["plate_corners_px"], float)
    cube_size = float(cal["cube_size_mm"])
    start_corner = ("AB", "BC", "CD", "DA").index(cal["robot_edge"])
    contours = [None] * 4
    for index, image in enumerate(images):
        if list(image.shape[:2][::-1]) != cal["image_size"]:
            raise ValueError("Image resolution differs from plate calibration")
        contours[(index + start_corner) % 4] = detect(
            image, old_plate, require_on_plate=False,
            saturation_min=cal.get("orange_saturation_min", 135),
        )
    centers = np.asarray([contour.mean(0) for contour in contours])
    distances_between = np.linalg.norm(centers[:, None] - centers[None, :], axis=2)
    np.fill_diagonal(distances_between, np.inf)
    if distances_between.min() < 15:
        raise ValueError("Corner captures repeat the same position; recapture each corner")
    if (
        not cv2.isContourConvex(centers.astype("float32"))
        or cv2.contourArea(centers.astype("float32"), oriented=True) <= 100
    ):
        raise ValueError("Corner capture order is incorrect; follow the highlighted corners")
    # The old quadrilateral supplies corner identity, not metric constraints.
    # Without this coarse quadrant check, a cyclically shifted capture sequence
    # on a square plate could fit perfectly while rotating every saved position.
    signs = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float)
    identity_transform = cv2.getPerspectiveTransform(
        old_plate.astype("float32"), signs.astype("float32")
    )
    approximate_positions = cv2.perspectiveTransform(
        centers.astype("float32").reshape(1, 4, 2), identity_transform
    )[0]
    if (approximate_positions * signs <= 0).any():
        raise ValueError("Corner capture order is incorrect; follow the highlighted corners")
    known_dimensions = cal.get("calibration_plate_dimensions_mm")
    dimensions = np.asarray(
        known_dimensions if known_dimensions is not None else plate_dimensions(cal),
        float,
    )
    if dimensions.shape != (2,) or not np.isfinite(dimensions).all() or (dimensions <= cube_size * 2).any():
        raise ValueError("Invalid inner plate dimensions")
    ok, rv, tv = cv2.solvePnP(
        plate_points(dimensions), old_plate, K, None, flags=cv2.SOLVEPNP_ITERATIVE
    )
    if not ok or tv[2, 0] <= cube_size:
        raise ValueError("Could not initialize the plate pose")
    observed = [edge_samples(contour, 48) for contour in contours]

    def unpack(params):
        return params[:3], params[3:6], dimensions if known_dimensions is not None else params[6:8]

    def predictions(params):
        rvec, tvec, dims = unpack(params)
        centers_mm = signs * (dims - cube_size) / 2
        return [
            visible_cube_hull(
                project(cube([*center, 0], cube_size), rvec, tvec, K),
                rvec, tvec, K, dims, cal.get("plate_wall_height_mm", 0),
            )
            for center in centers_mm
        ]

    def residual(params):
        return np.concatenate([
            np.r_[distances(obs, hull), distances(edge_samples(hull, 48), contour)]
            if len(hull) >= 3 else np.full(96, 1e3)
            for obs, contour, hull in zip(observed, contours, predictions(params))
        ])

    initial = np.r_[rv.ravel(), tv.ravel()]
    lower = [-np.inf] * 5 + [cube_size * 2]
    upper = [np.inf] * 6
    if known_dimensions is None:
        initial = np.r_[initial, dimensions]
        lower += [cube_size * 2, cube_size * 2]
        upper += [cube_size * 50, cube_size * 50]
    optimized = least_squares(
        residual, initial, bounds=(lower, upper), x_scale="jac",
        loss="soft_l1", f_scale=1.5, max_nfev=120,
    )
    rv, tv, dimensions = unpack(optimized.x)
    errors = np.sqrt(np.mean(residual(optimized.x).reshape(4, -1) ** 2, axis=1))
    rotation = cv2.Rodrigues(rv)[0]
    camera_in_plate = -rotation.T @ tv
    plate = project(plate_points(dimensions), rv, tv, K)
    if (
        not optimized.success
        or not np.isfinite(errors).all()
        or errors.max() > 3.0
        or camera_in_plate[2] >= -cube_size
        or (dimensions <= cube_size * 2.01).any()
        or (dimensions >= cube_size * 49.9).any()
    ):
        raise ValueError(
            "Four-corner calibration did not fit consistently. Keep the cube flat, "
            "align both sides with the inner edges, and recapture. "
            f"Contour errors: {', '.join(f'{value:.1f}' for value in errors)} px"
        )
    result = copy.deepcopy(cal)
    result.update(
        calibration_id=f"{cal['camera_id']}-corners-{uuid.uuid4().hex[:12]}",
        plate_dimensions_mm=dimensions.tolist(),
        plate_size_mm=float(max(dimensions)),
        plate_corners_px=plate.tolist(),
        accuracy_validated=False,
        calibration_quality={
            "method": "four-corner-cube-silhouettes",
            "dimensions_source": "known-inner-plate" if known_dimensions is not None else "cube-size",
            "contour_rmse_px": errors.tolist(),
            "cube_size_mm": cube_size,
        },
        notes="Automatic four-corner calibration; central placement accuracy not independently verified.",
    )
    validate_calibration(result)
    return result

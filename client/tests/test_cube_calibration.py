"""Four-corner calibration on synthetic images; no cameras or robot runtime."""

import copy
import unittest

import cv2
import numpy as np

from client.cube_tracker.estimator import (
    calibrate, cube, estimate, plate_points, project, validate_calibration,
)


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        cv2.setNumThreads(1)
        self.K = np.array([[700, 0, 320], [0, 700, 240], [0, 0, 1.]], float)
        self.rv = np.array([0.8, 0.15, 0.22])
        self.tv = np.array([0., 0., 600.])
        self.dimensions = np.array([185.12892, 185.12892])
        self.wall_height = 8.3325
        self.corners = project(plate_points(self.dimensions), self.rv, self.tv, self.K)
        self.cal = dict(
            calibration_id="old", camera_id="synthetic_right", image_size=[640, 480],
            K=self.K.tolist(), plate_size_mm=200, cube_size_mm=30,
            plate_corners_px=(self.corners + [[8, -5], [-7, -3], [5, 7], [-4, 4]]).tolist(),
            robot_edge="AB", accuracy_validated=False,
            calibration_plate_dimensions_mm=self.dimensions.tolist(),
            plate_wall_height_mm=self.wall_height,
            plate_wall_thickness_mm=2.92308,
        )

    def render(self, center, *, yaw=0, with_walls=True):
        image = np.zeros((480, 640, 3), np.uint8)
        vertices = project(cube([*center, yaw], 30), self.rv, self.tv, self.K)
        cv2.fillConvexPoly(image, cv2.convexHull(vertices.astype("float32")).round().astype("int32"), (0, 140, 255))
        if with_walls:
            # Render physical foreground wall boxes independently of the
            # estimator's visible-half-plane clipping implementation.
            camera = -cv2.Rodrigues(self.rv)[0].T @ self.tv
            w, h = self.dimensions / 2
            t = 2.92308
            boxes = [
                (-w-t, w+t, -h-t, -h, camera[1] < -h),
                (w, w+t, -h-t, h+t, camera[0] > w),
                (-w-t, w+t, h, h+t, camera[1] > h),
                (-w-t, -w, -h-t, h+t, camera[0] < -w),
            ]
            for x0, x1, y0, y1, foreground in boxes:
                if foreground:
                    wall = np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (0, -self.wall_height)])
                    pixels = project(wall, self.rv, self.tv, self.K)
                    cv2.fillConvexPoly(image, cv2.convexHull(pixels.astype("float32")).round().astype("int32"), (35, 35, 35))
        return image

    def images(self):
        centers = plate_points(self.dimensions - 30)[:, :2]
        return [self.render(center) for center in centers]

    def test_fixed_inner_dimensions_and_rim_recover_pose_from_stale_corners(self):
        before = copy.deepcopy(self.cal)
        fitted = calibrate(self.images(), self.cal)
        np.testing.assert_array_equal(fitted["plate_dimensions_mm"], self.dimensions)
        np.testing.assert_allclose(fitted["plate_corners_px"], self.corners, atol=1.8)
        self.assertEqual(self.cal, before)
        self.assertNotEqual(fitted["calibration_id"], "old")
        self.assertEqual(fitted["calibration_quality"]["dimensions_source"], "known-inner-plate")
        # A new interior placement was not used to calibrate the camera.
        result = estimate(self.render([24, -17], yaw=0.37), fitted)
        self.assertAlmostEqual(result["x_mm"], 24, delta=1.5)
        self.assertAlmostEqual(result["y_mm"], -17, delta=1.5)
        self.assertGreater(result["silhouette_iou"], 0.90)
        # Ordinary capture uses the same rim-aware fit at the occluded corner.
        center = -(self.dimensions - 30) / 2
        result = estimate(self.render(center), fitted)
        np.testing.assert_allclose([result["x_mm"], result["y_mm"]], center, atol=1.5)

    def test_robot_top_mapping_and_rectangular_plate(self):
        self.dimensions = np.array([190., 155.])
        self.corners = project(plate_points(self.dimensions), self.rv, self.tv, self.K)
        self.cal.update(
            plate_corners_px=(self.corners + 3).tolist(),
            calibration_plate_dimensions_mm=self.dimensions.tolist(), robot_edge="CD",
        )
        images = self.images()
        fitted = calibrate(images[2:] + images[:2], self.cal)
        np.testing.assert_allclose(fitted["plate_corners_px"], self.corners, atol=2)
        np.testing.assert_array_equal(fitted["plate_dimensions_mm"], self.dimensions)
        validate_calibration(fitted)

    def test_two_foreground_walls_at_diagonal_camera_pose(self):
        self.rv = np.array([0.8, -0.6, 0.2])
        self.corners = project(plate_points(self.dimensions), self.rv, self.tv, self.K)
        self.cal["plate_corners_px"] = (self.corners + [[4, -3], [-4, 2], [3, 4], [-2, 3]]).tolist()
        fitted = calibrate(self.images(), self.cal)
        np.testing.assert_allclose(fitted["plate_corners_px"], self.corners, atol=2)

    def test_cube_scale_can_recover_unknown_rectangular_dimensions(self):
        self.dimensions = np.array([210., 175.])
        self.corners = project(plate_points(self.dimensions), self.rv, self.tv, self.K)
        self.cal.pop("calibration_plate_dimensions_mm")
        self.cal["plate_corners_px"] = (self.corners + 3).tolist()
        fitted = calibrate(self.images(), self.cal)
        np.testing.assert_allclose(fitted["plate_dimensions_mm"], self.dimensions, atol=4)
        self.assertEqual(fitted["calibration_quality"]["dimensions_source"], "cube-size")

    def test_duplicate_reversed_and_inconsistent_captures_are_rejected(self):
        images = self.images()
        with self.assertRaisesRegex(ValueError, "repeat"):
            calibrate([images[0]] * 4, self.cal)
        with self.assertRaisesRegex(ValueError, "order"):
            calibrate(images[::-1], self.cal)
        with self.assertRaisesRegex(ValueError, "order"):
            calibrate(images[1:] + images[:1], self.cal)
        wrong = images.copy()
        wrong[2] = self.render([30, 30])
        with self.assertRaisesRegex(ValueError, "fit consistently"):
            calibrate(wrong, self.cal)

    def test_legacy_square_and_invalid_geometry(self):
        legacy = copy.deepcopy(self.cal)
        legacy.pop("calibration_plate_dimensions_mm")
        legacy.pop("plate_wall_height_mm")
        validate_calibration(legacy)
        legacy["plate_dimensions_mm"] = [10, 190]
        with self.assertRaisesRegex(ValueError, "dimensions"):
            validate_calibration(legacy)

    def test_camera_saturation_rejects_wood_during_calibration_and_capture(self):
        images = self.images()
        wood = cv2.cvtColor(np.uint8([[[20, 155, 180]]]), cv2.COLOR_HSV2BGR)[0, 0]
        for image in images:
            cv2.rectangle(image, (200, 75), (245, 105), tuple(map(int, wood)), -1)
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            calibrate(images, self.cal)
        self.cal["orange_saturation_min"] = 190
        fitted = calibrate(images, self.cal)
        np.testing.assert_allclose(fitted["plate_corners_px"], self.corners, atol=1.8)
        image = self.render([24, -17], yaw=0.37)
        cv2.rectangle(image, (245, 235), (272, 265), tuple(map(int, wood)), -1)
        result = estimate(image, fitted)
        self.assertAlmostEqual(result["x_mm"], 24, delta=1.5)
        self.assertAlmostEqual(result["y_mm"], -17, delta=1.5)


if __name__ == "__main__":
    unittest.main()

"""Alignment transforms, physical stereo references, and SDK capture ownership."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import h5py
import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def alignment(monkeypatch):
    spec = importlib.util.spec_from_file_location('camera_alignment_test', ROOT / 'scripts/align_cameras.py')
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def test_profile_capture_modes_mirrors_and_overrides(alignment):
    args = alignment.parse_args([])
    assert [pair.name for pair in args.pairs] == ['Side', 'Wrist']
    assert args.pairs[0].resolutions == ('1080p', '1080p')
    assert args.pairs[1].resolutions == ('720p', '720p')
    assert all(pair.fps == (15, 15) for pair in args.pairs)
    dynamic = alignment.parse_args(['--task-config', 'configs/task/dynamic_pick.py'])
    assert all(pair.resolutions == ('720p', '720p') and pair.fps == (30, 30) for pair in dynamic.pairs)
    args = alignment.parse_args(['--wrist-only', '--flip', 'both', '--wrist1', '123', '--fps', '60'])
    assert len(args.pairs) == 1
    assert args.pairs[0].serials[0] == 123
    assert args.pairs[0].mirrors == (True, True)
    assert args.pairs[0].fps == (60, 60)
    with pytest.raises(SystemExit):
        alignment.parse_args(['--side-only', '--fps', '60'])


def test_selected_eye_crop_mirror_and_stale_overlay(alignment):
    left = np.arange(6 * 8 * 3, dtype=np.uint8).reshape(6, 8, 3)
    right = 255 - left
    fresh = alignment.CameraView(left, right, 10., '')
    original = right.copy()
    frames, live = alignment.preview_frames([fresh, fresh], ['right', 'left'], [True, False],
                                           (4, 2), .25, 10.1, [[2, 1, 4, 2], None])
    expected = cv2.flip(right[1:3, 2:6], 1)
    np.testing.assert_array_equal(frames[0], expected)
    np.testing.assert_array_equal(frames[2], cv2.addWeighted(frames[0], .75, frames[1], .25, 0))
    np.testing.assert_array_equal(right, original)
    assert live == [True, True]
    stale = alignment.CameraView(left, right, 8., '')
    frames, live = alignment.preview_frames([fresh, stale], ['left', 'right'], [False, False], (8, 6), .5, 10.1)
    assert live == [True, False]
    np.testing.assert_array_equal(frames[1], (right * .3).astype(np.uint8))
    np.testing.assert_array_equal(frames[2], 0)


@pytest.mark.parametrize('box', [[-1, 0, 1, 1], [0, 0, 20, 1], [0, 0, 1.5, 1], [0, 0, 0, 1]])
def test_crop_rejects_invalid_boxes(alignment, box):
    with pytest.raises(ValueError):
        alignment.crop_preview(np.zeros((4, 4, 3)), box)


def test_dataset_reads_physical_eyes_by_frame_and_check_reference_without_sdk(alignment, tmp_path):
    for robot in (0, 1):
        for episode in ('10', '2'):
            path = tmp_path / f'robot{robot}/success/{episode}/traj.hdf5'
            path.parent.mkdir(parents=True)
            with h5py.File(path, 'w') as file:
                for prefix in ('exterior_image_1', 'wrist_image'):
                    for eye, color in [('left', [10, 20, 30]), ('right', [40, 50, 60])]:
                        images = np.broadcast_to(color, (2, 9, 16, 3)).astype(np.uint8).copy()
                        images[1] += 1
                        file.create_dataset(f'saved_observation/{prefix}_{eye}', data=images)
    references = alignment.DatasetReferences(tmp_path)
    assert list(references.episodes[0]) == ['2', '10']
    frame = references.read(1, 'side', '10', 1)
    assert frame.count == 2 and frame.index == 1
    np.testing.assert_array_equal(frame.left[0, 0], [31, 21, 11])
    np.testing.assert_array_equal(frame.right[0, 0], [61, 51, 41])
    assert alignment.main(['--dataset-root', str(tmp_path), '--check-reference']) == 0
    with pytest.raises(ValueError, match='invalid frame'):
        references.read(0, 'wrist', '2', 2)
    with h5py.File(tmp_path / 'robot0/success/2/traj.hdf5', 'a') as file:
        del file['saved_observation/wrist_image_right']
    with pytest.raises(ValueError, match='missing physical'):
        references.read(0, 'wrist', '2', 0)


def test_sdk_publishes_owned_stereo_pair_and_closes(alignment):
    mats = []

    class Mat:
        def __init__(self):
            self.data = np.zeros((2, 3, 4), np.uint8)
            self.free = Mock()
            mats.append(self)

        def get_data(self):
            return self.data

    class InitParameters(SimpleNamespace):
        def set_from_serial_number(self, serial):
            self.serial = serial

    camera = Mock()
    camera.open.return_value = camera.grab.return_value = 0
    sdk = SimpleNamespace(InitParameters=InitParameters, Mat=Mat, Camera=lambda: camera,
        RuntimeParameters=SimpleNamespace, RESOLUTION=SimpleNamespace(HD720='720p'),
        DEPTH_MODE=SimpleNamespace(NONE='none'), FLIP_MODE=SimpleNamespace(OFF='off'),
        ERROR_CODE=SimpleNamespace(SUCCESS=0), VIEW=SimpleNamespace(LEFT='left', RIGHT='right'),
        MEM=SimpleNamespace(CPU='cpu'))
    reader = alignment.ZedReader(sdk, 123, 15, '720p')

    def retrieve(image, eye, memory):
        image.data[:] = [1, 2, 3, 255] if eye == 'left' else [4, 5, 6, 255]
        if eye == 'right':
            reader.stop.set()
        return 0

    camera.retrieve_image.side_effect = retrieve
    reader._run()
    view = reader.snapshot()
    np.testing.assert_array_equal(view.left[0, 0], [1, 2, 3])
    np.testing.assert_array_equal(view.right[0, 0], [4, 5, 6])
    assert view.is_live(view.updated_at)
    for mat in mats:
        mat.data[:] = 0
        mat.free.assert_called_once_with('cpu')
    np.testing.assert_array_equal(view.left[0, 0], [1, 2, 3])
    camera.close.assert_called_once()
    params = camera.open.call_args.args[0]
    assert (params.serial, params.camera_resolution, params.camera_fps) == (123, '720p', 15)
    assert params.depth_mode == 'none'

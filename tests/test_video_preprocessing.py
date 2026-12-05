import sys
import types
import unittest
from unittest.mock import patch

import numpy as np

from utils import video_to_numpy


class FakeVideoCapture:
    def __init__(self, path):
        self.path = path
        self.frame_index = 0
        self.positions = []
        self.released = False

    def isOpened(self):
        return True

    def get(self, property_id):
        return 1000

    def set(self, property_id, value):
        self.frame_index = int(value)
        self.positions.append(self.frame_index)
        return True

    def read(self):
        color = np.array([self.frame_index % 256, 10, 20], dtype=np.uint8)
        return True, np.broadcast_to(color, (2, 2, 3)).copy()

    def release(self):
        self.released = True


class FakeCV2(types.ModuleType):
    CAP_PROP_FRAME_COUNT = 1
    CAP_PROP_POS_FRAMES = 2

    def __init__(self):
        super().__init__("cv2")
        self.capture = None

    def VideoCapture(self, path):
        self.capture = FakeVideoCapture(path)
        return self.capture

    @staticmethod
    def resize(frame, size):
        return np.broadcast_to(
            frame[0, 0],
            (size[1], size[0], 3),
        ).copy()


class VideoPreprocessingTests(unittest.TestCase):
    def test_matches_notebook_offsets_resize_normalization_and_layout(self):
        for path, first_frame in (
            ("/data/recording.mp4", 300),
            ("/data/cam/recording.mp4", 0),
        ):
            with self.subTest(path=path):
                cv2 = FakeCV2()
                with patch.dict(sys.modules, {"cv2": cv2}):
                    frames = video_to_numpy(path)

                self.assertEqual(frames.shape, (450, 3, 96, 96))
                self.assertEqual(frames.dtype, np.float32)
                np.testing.assert_allclose(
                    frames[0, :, 0, 0],
                    np.array([first_frame % 256, 10, 20]) / 255.0,
                )
                np.testing.assert_allclose(
                    frames[-1, :, 0, 0],
                    np.array([(first_frame + 449) % 256, 10, 20]) / 255.0,
                )
                self.assertEqual(
                    cv2.capture.positions,
                    list(range(first_frame, first_frame + 450)),
                )
                self.assertTrue(cv2.capture.released)


if __name__ == "__main__":
    unittest.main()

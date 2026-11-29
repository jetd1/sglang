"""The Inkling2 preprocessor uses the display orientation of camera JPEGs."""

import io
import unittest

import numpy as np
from PIL import Image

from sglang.srt.multimodal.inkling2.image_processing import _decode_rgb
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestInkling2ImageOrientation(CustomTestCase):
    def test_only_tagged_jpeg_changes_pixels(self):
        image = Image.new("RGB", (21, 12), "red")
        image.paste("blue", (9, 0, 21, 12))
        for format, orientation in [("JPEG", 6), ("JPEG", None), ("PNG", 6)]:
            with self.subTest(format=format, orientation=orientation):
                stream = io.BytesIO()
                exif = Image.Exif()
                if orientation is not None:
                    exif[274] = orientation
                image.save(stream, format=format, exif=exif)
                data = stream.getvalue()
                with Image.open(io.BytesIO(data)) as decoded:
                    if format == "JPEG" and orientation == 6:
                        decoded = decoded.transpose(Image.Transpose.ROTATE_270)
                    expected = np.asarray(decoded.convert("RGB"))
                actual = _decode_rgb(data)
                self.assertEqual(actual.shape, expected.shape)
                self.assertEqual(actual.tobytes(), expected.tobytes())


if __name__ == "__main__":
    unittest.main()

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import h5py
import numpy as np

from src.prepare import check_official, index_rgb, prepare, read_faces, resize_rgb
from src.protocol import audit, build, download, fetch, HASHES


class ProtocolTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path("data/protocol")
        fetch(root)
        cls.rows, cls.counts, cls.overlap = build(root)

    def test_grandtest(self):
        self.assertEqual(len(self.rows), 1679)
        self.assertEqual([r["masks_3d"] for r in self.counts], [137, 193, 186])
        self.assertEqual(self.counts[-1]["replay"], 80)
        self.assertEqual(self.counts[-1]["print"], 66)
        self.assertEqual(self.overlap["train_test"], 62)
        for row in self.rows:
            self.assertEqual(row["y"], int(row["kind"] == "live"))
            self.assertEqual(row["is_3d_mask"], int(row["kind"] in ("rigid_mask", "flexible_mask")))

    def test_mismatched_label(self):
        with self.assertRaisesRegex(ValueError, "Label mismatch"):
            audit([{**self.rows[0], "y": 1 - self.rows[0]["y"]}, *self.rows[1:]])

    def test_duplicate(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            audit(self.rows + [self.rows[0]])

    def test_leak(self):
        rows = [r.copy() for r in self.rows]
        next(r for r in rows if r["split"] == "test")["client_id"] = rows[0]["client_id"]
        with self.assertRaisesRegex(ValueError, "Client overlap"):
            audit(rows)

    def test_official_crosscheck(self):
        check_official(Path("data/protocol/WMCA_Grandtest.txt"), self.rows)
        with self.assertRaisesRegex(ValueError, "differs"):
            check_official(Path("data/protocol/WMCA_Grandtest.txt"), self.rows[:-1])

    def test_corrupt_cache(self):
        with TemporaryDirectory() as tmp:
            name = next(iter(HASHES))
            path = Path(tmp, name)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"truncated")
            with self.assertRaisesRegex(ValueError, "Checksum"):
                download(Path(tmp), name)


class PreparationTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.file = self.root / "sample.hdf5"
        self.rows = [{"recording": "sample", "split": "train", "y": 1}]
        with h5py.File(self.file, "w") as f:
            for n in [10, 2, 1, 11]:
                rgb = np.zeros((3, 13, 14), dtype="uint8")
                rgb[0] = n
                rgb[2] = 255
                f.create_dataset(f"Frame_{n}/array", data=rgb)

    def test_frame_order_and_channels(self):
        batch, keys = read_faces(self.file, 2)
        self.assertEqual(keys, ["Frame_2", "Frame_11"])
        self.assertEqual(batch.shape, (2, 3, 112, 112))
        self.assertEqual(batch.dtype, np.float32)
        np.testing.assert_allclose(batch[:, 0, 0, 0], [2/255, 11/255])
        self.assertEqual(batch.max(), 1)
        self.assertEqual(batch.min(), 0)
        self.assertEqual(resize_rgb(np.zeros((20, 20, 3))).shape, (3, 112, 112))

    def test_export(self):
        out = self.root / "crops"
        prepare(self.rows, index_rgb(self.root, self.rows), 2, out)
        with (out / "index.csv").open() as f:
            record = next(csv.DictReader(f))
        self.assertEqual(record["frames"], "Frame_2 Frame_11")
        self.assertEqual(np.load(out / record["array"]).shape, (2, 3, 112, 112))

    def test_missing_and_duplicate(self):
        with self.assertRaisesRegex(ValueError, "Missing"):
            index_rgb(self.root, [{"recording": "other"}])
        (self.root / "sample.h5").touch()
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            index_rgb(self.root, self.rows)

    def test_bad_images(self):
        with self.assertRaises(ValueError):
            resize_rgb(np.ones((4, 10, 10), dtype=np.uint8))
        with self.assertRaises(ValueError):
            resize_rgb(np.full((8, 8, 3), np.nan))
        with self.assertRaises(ValueError):
            read_faces(self.file, 10)


if __name__ == "__main__":
    unittest.main()

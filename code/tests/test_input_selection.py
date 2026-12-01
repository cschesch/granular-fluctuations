"""Full-content cache invalidation and standard WRDS input paths."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import mgp_core
import wrds_inputs


class CacheFingerprintChecks(unittest.TestCase):
    def test_changed_tail_and_middle_invalidate_same_size_input(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "input.bin"
            for size, offset in ((3 * 2**19, 5 * 2**18), (4 * 2**20, 2 * 2**20)):
                with self.subTest(size=size):
                    path.write_bytes(b"a" * size)
                    before = mgp_core.clean_panel_cache_path("panel", {"version": 1}, [path])
                    stat = path.stat()
                    with path.open("r+b") as stream:
                        stream.seek(offset)
                        stream.write(b"b")
                    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
                    after = mgp_core.clean_panel_cache_path("panel", {"version": 1}, [path])
                    self.assertNotEqual(before, after)
                    self.assertEqual(mgp_core._content_fingerprint(path), hashlib.sha256(path.read_bytes()).hexdigest())

    def test_cleaning_version_invalidates_existing_cache(self):
        with TemporaryDirectory() as directory:
            directory = Path(directory)
            source = directory / "input.csv"
            source.write_text("x\n1\n")
            with patch.object(mgp_core, "PANEL_CACHE_DIR", directory):
                old = mgp_core.clean_panel_cache_path("panel", {"version": 1}, [source])
                mgp_core.write_clean_panel_cache(old, {"cleaned": "old rule"})
                new = mgp_core.clean_panel_cache_path("panel", {"version": 2}, [source])
                self.assertNotEqual(old, new)
                self.assertIsNone(mgp_core.read_clean_panel_cache(new))
                self.assertTrue(old.exists())


class WrdsInputChecks(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        root_patch = patch.object(wrds_inputs, "ROOT", self.root)
        root_patch.start()
        self.addCleanup(root_patch.stop)
        self.path = self.root / "data/compustat/compustat_annual.csv.gz"
        self.path.parent.mkdir(parents=True)

    def test_only_the_standard_filename_is_used(self):
        (self.path.parent / "compustat_annual_wrds_2026-01-01.csv.gz").touch()
        self.assertEqual(wrds_inputs.wrds_path("compustat_annual"), self.path)
        self.assertEqual(wrds_inputs.verify_inputs([self.path]), [])

    def test_verified_input_records_hash_and_rejects_mismatched_metadata(self):
        self.path.write_bytes(b"first extract")
        checksum = hashlib.sha256(self.path.read_bytes()).hexdigest()
        sidecar = self.path.with_name("compustat_annual.metadata.json")
        sidecar.write_text(json.dumps({"sha256": checksum, "extracted_utc": "2026-11-02"}))
        [result] = wrds_inputs.verify_inputs([self.path, self.path])
        self.assertEqual(result, dict(dataset="compustat_annual", file=str(self.path.relative_to(self.root)),
                                      sha256=checksum, extracted_utc="2026-11-02"))
        self.path.write_bytes(b"other extract")
        with self.assertRaisesRegex(ValueError, "checksum differs"):
            wrds_inputs.verify_inputs([self.path])
        sidecar.unlink()
        [result] = wrds_inputs.verify_inputs([self.path])
        self.assertEqual(result["sha256"], hashlib.sha256(self.path.read_bytes()).hexdigest())


if __name__ == "__main__":
    unittest.main()

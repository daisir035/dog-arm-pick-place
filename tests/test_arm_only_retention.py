"""Task-folder pruning, using disposable directories only."""
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from arm_only_retention import prune


class RetentionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name) / 'gui'
        self.root.mkdir()

    def tearDown(self):
        self.temp.cleanup()

    def job(self, number, age):
        path = self.root / f'{number:032x}'
        path.mkdir()
        stamp = time.time() - age
        os.utime(path, (stamp, stamp))
        return path

    def test_oldest_beyond_limit_are_removed_except_protected(self):
        for number in range(5):
            self.job(number, age=100 - number)
        (self.root / 'services').mkdir()
        deleted = prune(self.root, keep=2, protected={f'{0:032x}'})
        self.assertEqual(sorted(deleted), [f'{1:032x}', f'{2:032x}'])
        self.assertEqual(sorted(p.name for p in self.root.iterdir()),
                         sorted([f'{0:032x}', f'{3:032x}', f'{4:032x}', 'services']))

    def test_cli_keeps_the_latest_grasp_record(self):
        for number in range(25):
            self.job(number, age=100 - number)
        held = self.root / f'{0:032x}'
        (self.root.parent / 'latest_grab.json').write_text(json.dumps(dict(plan=str(held / 'grab.json'))))
        script = Path(__file__).resolve().parents[1] / 'shared/arm_only_retention.py'
        subprocess.run([sys.executable, str(script), str(self.root)], check=True)
        self.assertTrue(held.exists())
        self.assertEqual(len(list(self.root.iterdir())), 21)


if __name__ == '__main__':
    unittest.main()

"""The two deployment sides stay separate: nothing here runs code from the other side."""
import ast
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONTROL_ONLY = {'pybullet', 'yourdfpy', 'viser', 'torch', 'scipy', 'sam3', 'yaml'}
SERVER_ONLY = {'pyAgxArm', 'pyrealsense2', 'can'}


def modules(directory):
    return {path.stem for path in (ROOT / directory).glob('*.py')}


def imports(path):
    found = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            found.update(alias.name.split('.')[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            found.add(node.module.split('.')[0])
    return found


class BoundaryTests(unittest.TestCase):
    def side(self, directory):
        for path in (ROOT / directory).glob('*.py'):
            yield path, imports(path)

    def test_server_needs_nothing_from_the_control_side(self):
        forbidden = modules('control') | CONTROL_ONLY
        for path, found in self.side('server'):
            self.assertFalse(found & forbidden, path.name)

    def test_control_never_touches_the_arm_or_camera(self):
        forbidden = modules('server') | SERVER_ONLY
        for path, found in self.side('control'):
            self.assertFalse(found & forbidden, path.name)

    def test_shared_code_depends_on_neither_side(self):
        forbidden = modules('server') | modules('control') | CONTROL_ONLY | SERVER_ONLY
        for path, found in self.side('shared'):
            self.assertFalse(found & forbidden, path.name)

    def test_no_module_name_exists_on_both_sides(self):
        self.assertFalse(modules('server') & modules('control'))
        self.assertFalse((modules('server') | modules('control')) & modules('shared'))

    def test_nothing_depends_on_the_old_checkout(self):
        for directory in ('server', 'control', 'shared'):
            for path in (ROOT / directory).glob('*.py'):
                text = path.read_text()
                self.assertNotIn('OpenClawPi', text.replace('openclawpi', ''), path.name)
                self.assertNotIn('/home/dell', text, path.name)

    def test_page_assets_are_on_the_control_side_only(self):
        self.assertTrue((ROOT / 'control/console/index.html').is_file())
        self.assertFalse(any(p.suffix == '.html' for p in (ROOT / 'server').rglob('*')))


if __name__ == '__main__':
    unittest.main()

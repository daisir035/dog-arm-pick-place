"""Keep only the newest GUI task folders; shared local/edge code with no hardware imports."""
import json
import re
import shutil
import sys
from pathlib import Path

KEEP = 20


def prune(root, *, keep=KEEP, protected=()):
    """Delete the oldest task folders beyond `keep`, never a protected one."""
    root = Path(root)
    if not root.is_dir():
        return []
    jobs = sorted((d for d in root.iterdir() if re.fullmatch('[0-9a-f]{32}', d.name) and d.is_dir()),
                  key=lambda d: d.stat().st_mtime, reverse=True)
    deleted = [d.name for d in jobs[keep:] if d.name not in protected]
    for name in deleted:
        shutil.rmtree(root / name)
    return deleted


if __name__ == '__main__':
    root = Path(sys.argv[1])
    state = root.parent / 'latest_grab.json'
    # The latest grasp records the object size that placement needs.
    protected = {Path(json.loads(state.read_text())['plan']).parent.name} if state.is_file() else set()
    prune(root, protected=protected)

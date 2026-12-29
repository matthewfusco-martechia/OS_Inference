"""Render one two-command launcher from the frozen exclusive sender wrapper."""
from hashlib import sha256
from pathlib import Path
import sys

PARENT=Path(__file__).resolve().parents[2]/"scripts/project/sender_pair.sh"
PIN="190d6c9571b797119c2639987fbe7e9998e8349eaf5ce3d0e905c78ff13f4a34"


def render(parent=PARENT):
    if parent.resolve()!=parent or not parent.is_file():
        raise ValueError("missing sender wrapper")
    src=parent.read_bytes()
    if sha256(src).hexdigest()!=PIN:
        raise ValueError("changed paired launcher")
    old=b'    warm|prefix|transition|boundaries|packed) script="Research/ProjectPathCheck/$kind.py" ;;'
    new=b'    generation-interrupt) script="Research/ProjectGenerationInterrupt/study.py" ;;'
    if src.count(old)!=1:
        raise ValueError("sender wrapper lost its only dispatch")
    return src.replace(old,new)


if __name__=="__main__":
    sys.stdout.buffer.write(render())

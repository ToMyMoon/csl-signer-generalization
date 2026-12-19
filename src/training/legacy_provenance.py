"""Recognize historical entry-point bytes below the added formal CLI dispatch."""
import hashlib

from src.training.sanity import ROOT, sha


ENTRY_POINTS = {"scripts/train.py", "scripts/evaluate.py"}
POSITION_EXTENSIONS = {"src/training/baseline.py", "src/features/representations.py"}


def matches_historical_source(relative, expected, *, revision="P02 dispatch"):
    path = ROOT / relative
    if sha(path) == expected:
        return True
    permitted = {"P02 dispatch": ENTRY_POINTS, "P03 extension": POSITION_EXTENSIONS}[revision]
    if relative not in permitted:
        return False
    projected = []
    inside = False
    for line in path.read_bytes().splitlines(keepends=True):
        if line.strip() == f"# {revision} begin".encode():
            inside = True
        elif line.strip() == f"# {revision} end".encode():
            inside = False
        elif inside:
            prefix = b"# Original: "
            if line.startswith(prefix):
                projected.append(line[len(prefix):])
        else:
            projected.append(line)
    return hashlib.sha256(b"".join(projected)).hexdigest() == expected
# P04 extension begin


P04_FILES = {
    "src/training/baseline.py", "src/training/legacy_provenance.py",
    "src/features/representations.py", "src/features/landmark_augmentation.py",
}


def matches_pre_region_source(relative, expected, stage):
    from re import sub, escape

    source = (ROOT / relative).read_bytes()
    if hashlib.sha256(source).hexdigest() == expected:
        return True
    revisions = ["P04 extension"] if relative in P04_FILES else []
    # P06 extension begin
    if relative in {"src/training/baseline.py", "src/training/legacy_provenance.py"}:
        revisions.insert(0, "P06 extension")
    # P06 extension end
    # P05 extension begin
    if relative in {"src/training/baseline.py", "src/training/legacy_provenance.py",
                    "src/features/gruber_regions.py", "src/features/representations.py"}:
        # P06 extension begin
# Original:         revisions.insert(0, "P05 extension")
        revisions.insert(1 if revisions[:1] == ["P06 extension"] else 0, "P05 extension")
        # P06 extension end
    # P05 extension end
    if stage == "M2" and relative in POSITION_EXTENSIONS:
        revisions.append("P03 extension")
    for revision in revisions:
        marker = escape(revision.encode())
        pattern = rb"(?m)^ *# "+marker+rb" begin\r?\n([\s\S]*?)^ *# "+marker+rb" end\r?\n"
        source = sub(pattern, lambda match: b"".join(
            line[len(b"# Original: "):] for line in match[1].splitlines(keepends=True)
            if line.startswith(b"# Original: ")), source)
        if hashlib.sha256(source).hexdigest() == expected:
            return True
    return False
# P04 extension end

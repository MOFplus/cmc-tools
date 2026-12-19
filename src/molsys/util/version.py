"""Version stamp of cmc-tools (molsys, pylmps, ...)

The stamp records which code produced a result (printed by pylmps.setup and stored in
mfp5 files). It is determined once per process, nothing is printed on import:

- development checkout (the package is tracked in a git work tree, e.g. the editable
  pixi install): from git at runtime, because the installed metadata is only updated by
  a reinstall and gets stale with every new commit.
  version = git describe, e.g. "2026.12.0-3-g19bf5dfb" or just "19bf5dfb" without a tag
- installed package (wheel, pip/pixi install from a clone or an archive): from the
  package metadata, stamped by hatch-vcs from git at build time (no git needed at
  runtime), e.g. "2026.12.0" (release tag) or "0.0.1.dev3735+g19bf5dfb"; a suffix
  ".d<date>" means the package was built with uncommitted changes.
"""

import subprocess
from importlib import metadata
from pathlib import Path

DIST_NAME = "cmc-tools"

_stamp = None


def _git(cwd, *args):
    return subprocess.run(
        ["git", "-C", str(cwd), *args], capture_output=True, text=True, timeout=10, check=True
    ).stdout.strip()


def git_info(path):
    """(describe, short commit, dirty) of the git checkout that tracks path, or None

    path is a package file or directory. None is returned if git is not available, if
    path is not in a git work tree, or if its __init__.py is not tracked there (e.g. a
    package installed into a pixi/conda env that lies inside another git checkout).
    """
    path = Path(path).resolve()
    pkg_dir = path if path.is_dir() else path.parent
    try:
        if _git(pkg_dir, "ls-files", "--", "__init__.py") == "":
            return None
        # fixed hash length (9, as in the hatch-vcs version) so that the same commit gives
        # the same stamp on every machine (git's default length depends on the repo size)
        describe = _git(
            pkg_dir, "describe", "--tags", "--long", "--always", "--abbrev=9", "--match", "[0-9]*"
        )
        commit = _git(pkg_dir, "rev-parse", "--short=9", "HEAD")
        dirty = _git(pkg_dir, "status", "--porcelain", "--untracked-files=no") != ""
    except (OSError, subprocess.SubprocessError):
        return None
    return describe, commit, dirty


def _stamp_from_metadata():
    try:
        version = metadata.version(DIST_NAME)
    except metadata.PackageNotFoundError:
        return {"version": "unknown", "commit": "unknown", "dirty": None, "source": "none"}
    commit = "unknown"
    dirty = False
    if "+" in version:
        for part in version.split("+", 1)[1].split("."):
            if part.startswith("g") and len(part) > 1:
                commit = part[1:]
            elif part.startswith("d") and part[1:].isdigit():
                dirty = True
    return {"version": version, "commit": commit, "dirty": dirty, "source": "metadata"}


def get_stamp():
    """version stamp of cmc-tools as a dict (json serializable)

    keys: version, commit (short hash or "unknown"), dirty (uncommitted changes:
    True/False, None if unknown), source ("git", "metadata" or "none")
    """
    global _stamp
    if _stamp is None:
        info = git_info(Path(__file__).resolve().parent.parent)  # the molsys package
        if info is not None:
            describe, commit, dirty = info
            _stamp = {"version": describe, "commit": commit, "dirty": dirty, "source": "git"}
        else:
            _stamp = _stamp_from_metadata()
    return dict(_stamp)


def stamp_string(stamp=None):
    """one line description of a stamp (default: the cmc-tools stamp)"""
    if stamp is None:
        stamp = get_stamp()
    s = "cmc-tools %s" % stamp["version"]
    if stamp["source"] == "git":
        s += " (git checkout, commit %s" % stamp["commit"]
        s += ", UNCOMMITTED CHANGES)" if stamp["dirty"] else ")"
    elif stamp["dirty"]:
        s += " (built with uncommitted changes)"
    return s

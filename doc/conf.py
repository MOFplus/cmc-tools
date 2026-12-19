# Sphinx configuration for the cmc-tools documentation
#
# The pages are Markdown (MyST), the API reference is generated from the docstrings
# (autodoc/autosummary, Google and NumPy style via napoleon).
#
# Build locally:   pixi run docs        (result in doc/_build/html/index.html)
# Read the Docs:   see .readthedocs.yaml and doc/requirements.txt

import sys
from pathlib import Path

DOC = Path(__file__).resolve().parent
ROOT = DOC.parent

# the packages are imported from the source tree (no installation needed, e.g. on Read the Docs)
sys.path.insert(0, str(ROOT / "src"))

# -- project information -----------------------------------------------------

project = "cmc-tools"
author = "CMC group, Ruhr University Bochum"
copyright = "2021-2026, " + author

# version stamp (git describe in a checkout): molsys/util/version.py needs only the
# standard library, so it is loaded directly; importing molsys would need mpi4py, which is
# not installed on Read the Docs (it is mocked only while autodoc runs)
try:
    import importlib.util

    _spec = importlib.util.spec_from_file_location(
        "_cmc_version", ROOT / "src" / "molsys" / "util" / "version.py"
    )
    _version = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_version)
    release = _version.get_stamp()["version"]
except Exception:
    release = "unknown"
version = release

# -- general -----------------------------------------------------------------

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.mathjax",
]

source_suffix = {".md": "markdown", ".rst": "restructuredtext"}
root_doc = "index"

# the old per-package sphinx projects are not part of this documentation
exclude_patterns = ["_build", "ff_gen", "mofplus"]

# MyST: anchors for headings (links like install.md#build-lammps), math with $...$
myst_heading_anchors = 3
myst_enable_extensions = ["colon_fence", "deflist", "dollarmath"]

# -- API documentation -------------------------------------------------------

autosummary_generate = True
autosummary_imported_members = False
autodoc_default_options = {
    "members": True,
    "show-inheritance": True,
    # document only what a module defines itself (packages re-export classes in __all__,
    # e.g. weaver.framework is a module and a class: avoids duplicate descriptions)
    "ignore-module-all": True,
}
autodoc_member_order = "bysource"
autodoc_typehints = "description"

# modules that are not needed to read the docstrings (compiled, heavy or optional
# dependencies): replaced by mock objects during the build
autodoc_mock_imports = [
    "lammps",
    "graph_tool",
    "mpi4py",
    "openbabel",
    "pybel",
    "ovito",
    "pymatgen",
    "ase",
    "spglib",
    "CifFile",
    "numba",
    "chemcoord",
    "pandas",
    "matplotlib",
    "mpl_toolkits",
    "prompt_toolkit",
    "prettytable",
    "tqdm",
    "requests",
]

napoleon_google_docstring = True
napoleon_numpy_docstring = True

# -- HTML --------------------------------------------------------------------

html_theme = "sphinx_rtd_theme"
html_title = f"cmc-tools {release}"
html_static_path = ["_static"]
# table cells wrap their text (the theme keeps them on one line)
html_css_files = ["custom.css"]

"""Sphinx configuration for Reflame."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from reflame import __version__

project = "Reflame"
copyright = "2023–2026, Thieu"
author = "Thieu"
release = __version__
extensions = ["sphinx.ext.autodoc", "sphinx.ext.napoleon", "sphinx.ext.viewcode"]
html_theme = "sphinx_rtd_theme"
autodoc_member_order = "bysource"

# These generated methods contain cross-references internal to scikit-learn's docs.
autodoc_default_options = {
    "exclude-members": "get_metadata_routing,set_fit_request,set_score_request,set_predict_request,set_transform_request,set_inverse_transform_request"
}

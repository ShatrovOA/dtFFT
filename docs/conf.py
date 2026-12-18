# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

import enum
import glob
import os
import subprocess
import sys

from enum_tools.autoenum import EnumDocumenter
from sphinx.pycode import ModuleAnalyzer

project = "dtFFT"
copyright = "2025, Oleg Shatrov"
author = "Oleg Shatrov"
release = "latest"

root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

try:
    import dtfft  # noqa: F401
except ModuleNotFoundError:
    pattern = os.path.join(root, "_skbuild", "*", "setuptools", "lib.*")
    candidates = sorted(glob.glob(pattern))
    if candidates:
        sys.path.insert(0, candidates[0])
        print("candidates = ", candidates[0], file=sys.stderr)
    import dtfft  # noqa: F401


def _inject_docs_optional_symbols(mod):
    class Platform(enum.Enum):
        """Execution platform for dtFFT plans."""

        def __new__(cls, value, doc: str):
            obj = object.__new__(cls)
            obj._value_ = value
            obj.__doc__ = doc
            return obj

        HOST = (1, "Run on the CPU. This is the default even when dtFFT is built with CUDA support.")
        CUDA = (2, "Run on a CUDA-capable GPU.")

    class CompressionMode(enum.Enum):
        """Compression mode."""

        def __new__(cls, value, doc: str):
            obj = object.__new__(cls)
            obj._value_ = value
            obj.__doc__ = doc
            return obj

        LOSSLESS = (1, "Lossless compression mode.")
        FIXED_RATE = (2, "Fixed rate compression mode.")
        FIXED_PRECISION = (3, "Fixed precision compression mode.")
        FIXED_ACCURACY = (4, "Fixed accuracy compression mode.")

    class CompressionLib(enum.Enum):
        """Compression backend library."""

        def __new__(cls, value, doc: str):
            obj = object.__new__(cls)
            obj._value_ = value
            obj.__doc__ = doc
            return obj

        NONE = (-111, "No compression library selected.")
        ZFP = (11, "Use ZFP compression library.")
        SZ3 = (21, "Use SZ3 compression library.")
        SZP = (31, "Use SZp compression library.")
        # CUSZ = (41, "Use cuSZ GPU compression library.")
        CUSZP = (51, "Use cuSZp GPU compression library.")
        BITCOMP = (61, "Use bitcomp compression library.")

    class CompressionConfig:
        """Compression configuration for transpose/reshape paths.

        Parameters
        ----------
        compression_lib : CompressionLib, optional
            Compression library to use. Default is CompressionLib.ZFP.
        compression_mode : CompressionMode, optional
            Compression mode to use. Default is CompressionMode.LOSSLESS.
        rate : float, optional
            Target rate for fixed rate mode. Ignored for other modes. Default is 0.0.
        precision : int, optional
            Target precision for fixed precision mode. Ignored for other modes. Default is 0.0.
        tolerance : float, optional
            Target tolerance for fixed accuracy mode. Ignored for other modes. Default is 0.0.
        """

        def __init__(
            self,
            compression_lib: CompressionLib = CompressionLib.ZFP,
            compression_mode: CompressionMode = CompressionMode.LOSSLESS,
            rate: float = 0.0,
            precision: int = 0,
            tolerance: float = 0.0,
        ): ...

    for cls in (Platform, CompressionMode, CompressionLib, CompressionConfig):
        cls.__module__ = "dtfft"
        cls.__qualname__ = cls.__name__

    if not hasattr(mod, "Platform"):
        mod.Platform = Platform
    if not hasattr(mod, "CompressionMode"):
        mod.CompressionMode = CompressionMode
    if not hasattr(mod, "CompressionLib"):
        mod.CompressionLib = CompressionLib
    if not hasattr(mod, "CompressionConfig"):
        mod.CompressionConfig = CompressionConfig


if os.environ.get("DTFFT_DOCS_FAKE_OPTIONAL", "").lower() in ("1", "true", "yes", "on"):
    _inject_docs_optional_symbols(dtfft)


class DtfftEnumDocumenter(EnumDocumenter):
    def document_members(self, all_members=False):
        source = self.get_sourcename()
        members = self.object.__members__
        # Enum aliases share a runtime docstring. The stub documents each name separately.
        attr_docs = {}
        if len(members) != len(self.object):
            stub = os.path.join(root, "src", "api", "python", "_dtfft.pyi")
            self.env.note_dependency(stub)
            attr_docs = ModuleAnalyzer.for_file(stub, "dtfft._dtfft").find_attr_docs()

        for name, member in members.items():
            self.add_line(f".. py:attribute:: {name}", source)
            self.add_line("", source)
            doc = attr_docs.get((self.object.__name__, name))
            if not doc and member.__doc__ and member.__doc__ != self.object.__doc__:
                doc = member.__doc__.splitlines()
            if doc:
                for line in doc:
                    self.add_line(f"   {line}", source)
                self.add_line("", source)


def setup(app):
    app.add_autodocumenter(DtfftEnumDocumenter, override=True)

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    "breathe",
    "sphinxfortran.fortran_domain",
    "sphinx_tabs.tabs",
    "sphinx_copybutton",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "enum_tools.autoenum",
]

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

autodoc_member_order = "bysource"
# autodoc_typehints = 'description'
# autoclass_content = 'init'


# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = "furo"
html_static_path = ["_static"]
html_logo = "images/logo.png"
html_favicon = "images/favicon.png"

breathe_projects = {"dtFFT": "xml/"}
breathe_default_project = "dtFFT"

read_the_docs_build = os.environ.get("READTHEDOCS", None) == "True"

if read_the_docs_build:
    subprocess.call("doxygen", shell=True)

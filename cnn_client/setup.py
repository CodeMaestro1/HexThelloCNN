from __future__ import annotations

from pathlib import Path

from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup
from setuptools import find_namespace_packages

ROOT = Path(__file__).resolve().parent

ext_modules = [
    Pybind11Extension(
        "hexothello_rules",
        sources=[
            "bridge.cpp",
            "../board.c",
        ],
        include_dirs=[
            "..",
        ],
        language="c++",
        cxx_std=17,
        extra_compile_args=["-O3"],
    )
]

setup(
    name="hexothello-cnn-client",
    version="0.0.1",
    package_dir={"": "python_pkg"},
    packages=find_namespace_packages("python_pkg"),
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
)

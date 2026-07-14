"""
setup.py — build fast_indicators C++ extension

Usage:
    cd cpp
    python3 setup.py build_ext --inplace

    # Then copy the .so up to the project root:
    cp fast_indicators*.so ../

    # Or build and install in one step from project root:
    python3 cpp/setup.py build_ext --inplace --build-lib .

The produced .so is placed in cpp/ then referenced by indicator_bridge.py.
"""

from setuptools import setup, Extension
import sysconfig
import os

# Use Python's own include path — no pybind11 required
py_include = sysconfig.get_path("include")

ext = Extension(
    name="fast_indicators",
    sources=["fast_indicators.cpp"],
    include_dirs=[py_include],
    language="c++",
    extra_compile_args=[
        "-std=c++17",
        "-O3",               # maximum optimisation
        "-march=native",     # use AVX2/SSE4 if available on this CPU
        "-ffast-math",       # allow reassociation; safe for our use case
        "-fvisibility=hidden",
        "-Wall",
        "-Wno-unused-parameter",
    ],
    extra_link_args=["-s"],  # strip symbols → smaller .so
)

setup(
    name="fast_indicators",
    version="30.0.0",
    description="NIFTY EDGE v30 — C++ indicator kernels",
    ext_modules=[ext],
)

#!/usr/bin/env python

import os
import sys
from pathlib import Path

import torch
from setuptools import find_packages, setup
from torch.utils.cpp_extension import BuildExtension, CppExtension, CUDA_HOME, CUDAExtension


def get_extensions():
    if os.name == "nt" and os.environ.get("VSCMD_ARG_TGT_ARCH"):
        # Use the compiler already configured by the Visual Studio developer shell.
        os.environ.setdefault("DISTUTILS_USE_SDK", "1")
    extension = CppExtension
    patterns = ["*.cpp", "cpu/*.cpp"]
    macros = []
    compile_args = {"cxx": []}
    if torch.version.cuda and (torch.cuda.is_available() or os.environ.get("TORCH_CUDA_ARCH_LIST")):
        if not CUDA_HOME:
            raise RuntimeError("Set CUDA_HOME to the CUDA Toolkit directory to build DCNv2 for GPU.")
        nvcc = Path(CUDA_HOME) / "bin" / ("nvcc.exe" if os.name == "nt" else "nvcc")
        if not nvcc.is_file():
            raise RuntimeError(f"CUDA compiler not found: {nvcc}. Check CUDA_HOME.")
        extension = CUDAExtension
        patterns.append("cuda/*.cu")
        macros.append(("WITH_CUDA", None))
        compile_args["nvcc"] = [
            "-DCUDA_HAS_FP16=1",
            "-D__CUDA_NO_HALF_OPERATORS__",
            "-D__CUDA_NO_HALF_CONVERSIONS__",
            "-D__CUDA_NO_HALF2_OPERATORS__",
        ]

    extensions_dir = Path(__file__).resolve().parent / "src"
    sources = []
    for pattern in patterns:
        files = sorted(extensions_dir.glob(pattern))
        if not files:
            raise RuntimeError(f"Missing DCNv2 sources: {pattern}")
        sources.extend(str(path) for path in files)

    # Locate PyTorch shared libraries at runtime on Linux.
    library_dirs = (Path(torch.__file__).resolve().parent / "lib", Path(sys.prefix) / "lib")
    extra_link_args = [f"-Wl,-rpath,{p}" for p in library_dirs if os.name != "nt" and p.is_dir()]

    return [
        extension(
            "_ext",
            sources,
            include_dirs=[str(extensions_dir)],
            define_macros=macros,
            extra_compile_args=compile_args,
            extra_link_args=extra_link_args,
        )
    ]


setup(
    name="DCNv2",
    version="0.1",
    author="charlesshang",
    url="https://github.com/charlesshang/DCNv2",
    description="deformable convolutional networks",
    packages=find_packages(exclude=("configs", "tests")),
    ext_modules=get_extensions(),
    cmdclass={"build_ext": BuildExtension},
)

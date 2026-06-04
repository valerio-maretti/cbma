import platform
import sys

from setuptools import Extension, setup

machine = platform.machine().lower()


def get_ext_modules():
    import numpy

    if sys.platform == "win32":
        # extra_compile_args = ["/O2", "/arch:AVX2", "-std=c++11"]  # "/W4"
        extra_compile_args = ["/std:c++11"]  # "/W4"
    else:
        extra_compile_args = ["-std=c++11"]  # "-Wall"
        if sys.platform == "darwin":  # placeholders
            if "x86_64" in machine:
                # extra_compile_args.extend(["-O2", "-arch", "x86_64"])
                pass
            elif "arm" in machine or "aarch64" in machine:
                # extra_compile_args.extend(["-O2", "-arch", "arm64"])
                pass
        else:
            # extra_compile_args.extend(["-O2", "-march=native"])  # "-Wall"
            pass

    ext_kwargs = {
        "include_dirs": [numpy.get_include()],
        "define_macros": [("NPY_NO_DEPRECATED_API", "NPY_1_7_API_VERSION")],
        "extra_compile_args": extra_compile_args,
    }

    main_solver = Extension(
        "cbma._solver",
        language="c++",
        sources=[
            "src/cbma/_auxiliaries.cpp",
            "src/cbma/_util.cpp",
            "src/cbma/_starting_point.cpp",
            "src/cbma/_solver.cpp",
        ],
        **ext_kwargs,
    )
    return [main_solver]


if __name__ == "__main__":
    setup(ext_modules=get_ext_modules())

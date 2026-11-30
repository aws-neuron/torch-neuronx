"""Shared Python configuration for all Bazel files."""

PythonVersion = struct(
    PY310 = "3.10",
    PY311 = "3.11",
    PY312 = "3.12",
    PY313 = "3.13",
    PY314 = "3.14",
)

DEFAULT_PYTHON_VERSION = PythonVersion.PY310

# SHA256 for PyTorch 2.14.0 CPU wheels (manylinux_2_28_<arch>)
TORCH_SHA256 = {
    "x86_64": {
        PythonVersion.PY310: "019463a7566401db8b1ed142026086db8fa680abda49ec41a60a8718d88e891d",
        PythonVersion.PY311: "673dbf5c9bbadfffab7a386b6dd7a0c219f1408a328b7b4e86d0ae551cdafa42",
        PythonVersion.PY312: "a09987c95ec4cffdb6df798d3d641558110a334cfccce22f2f046d83142bc260",
        PythonVersion.PY313: "160e1bc46aeded3111d2801f8ae10dc9a1b946843a7e126b4dbf5e19c5706e95",
        PythonVersion.PY314: "b2cd92bce63d40bf6fc2e5d840fc2f0063bd180a242daa761cb6088cc2f46e27",
    },
    "aarch64": {
        PythonVersion.PY310: "7beed32d29ad533bb32fb5122f34050c54286d0a3933024edf7e36c489ce3c82",
        PythonVersion.PY311: "08894195f84541edcbd09072e6c53b791d4cdd09f650b05473f35718a848fd7b",
        PythonVersion.PY312: "da8140c3d4a41500d29710e35bf8e66a4295ec31026487c69f54a3f583310f8d",
        PythonVersion.PY313: "092d5c12938850dfbd90a654b3c8dac34c33e300f88eb19ee6f4ef93992c6347",
        PythonVersion.PY314: "27b34640fea7268862961b734c723873e15b1c2657b1eb84bcfac053e5841527",
    },
}

def format_python_wheel_tag(python_version):
    """Format Python version for wheel tags (e.g., '3.10' -> 'cp310-cp310')."""
    version_no_dot = python_version.replace(".", "")
    return "cp{}-cp{}".format(version_no_dot, version_no_dot)

def get_torch_wheel_arch(os_arch):
    """Map a Bazel host arch (module_ctx.os.arch) to the PyTorch wheel arch."""
    if os_arch in ("aarch64", "arm64"):
        return "aarch64"
    if os_arch in ("amd64", "x86_64"):
        return "x86_64"
    fail("Host arch {} has no PyTorch CPU wheel. Use x86_64 or aarch64.".format(os_arch))

def get_torch_sha256(python_version, arch = "x86_64"):
    """Get SHA256 for PyTorch wheel for given Python version and wheel arch."""
    shas = TORCH_SHA256[arch]
    return shas.get(python_version, shas.get(DEFAULT_PYTHON_VERSION))

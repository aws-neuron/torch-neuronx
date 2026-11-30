"""Module extension for PyTorch dependency.
See https://bazel.build/rules/lib/repo/local.
"""

load("@bazel_tools//tools/build_defs/repo:local.bzl", "new_local_repository")
load("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")
load("//bazel:python_config.bzl", "format_python_wheel_tag", "get_torch_sha256", "get_torch_wheel_arch", "DEFAULT_PYTHON_VERSION")


def _torch_extension_impl(module_ctx):
    """Implementation of the torch extension."""
    torch_path = module_ctx.getenv("PYTORCH_LOCAL_PATH")
    use_external = module_ctx.getenv("PYTORCH_USE_EXTERNAL") == "1"

    if torch_path and not use_external:
        # Use local PyTorch installation
        new_local_repository(
            name = "torch",
            build_file = Label("//bazel:torch.BUILD"),
            path = torch_path,
        )
    else:
        torch_version = module_ctx.getenv("PYTORCH_VERSION")
        python_version = module_ctx.getenv("PYTHON_VERSION") or DEFAULT_PYTHON_VERSION
        python_wheel_tag = format_python_wheel_tag(python_version)
        arch = get_torch_wheel_arch(module_ctx.os.arch)
        sha256 = get_torch_sha256(python_version, arch)

        # Download and extract PyTorch wheel
        http_archive(
            name = "torch",
            urls = ["https://download.pytorch.org/whl/cpu/torch-{}%2Bcpu-{}-manylinux_2_28_{}.whl".format(torch_version, python_wheel_tag, arch)],
            sha256 = sha256,
            build_file = Label("//bazel:torch.BUILD"),
            strip_prefix = "torch",
            type = "zip",
        )

    return module_ctx.extension_metadata(
        root_module_direct_deps = ["torch"],
        root_module_direct_dev_deps = [],
    )

torch_extension = module_extension(
    implementation = _torch_extension_impl,
    environ = ["PYTORCH_LOCAL_PATH", "PYTORCH_USE_EXTERNAL", "PYTORCH_VERSION", "PYTHON_VERSION"],
    # The torch wheel URL and SHA256 depend on the host arch.
    arch_dependent = True,
)

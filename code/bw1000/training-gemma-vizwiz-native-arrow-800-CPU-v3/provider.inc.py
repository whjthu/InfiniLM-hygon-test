PROVIDER_STEP = "1103606.6041"
PROVIDER_READBACK_SHA256 = "abb4735cc8c3eaa8a34950825f9ad06a9726de978b32c1b923421817188b2f83"
PROVIDER_STDOUT_SHA256 = "db719dd33424dc3374116f306ac1bbcd7289eb0358fb12d15f61d1a137987226"
REJECTED_V2_REQUEST = "a4c2a479bb754a90868b0e6956be8b5d"
PROVIDER_REQUESTS = ("d80595166b024bdbb939b871b40d7b1f", "6208b472cb1549b8b8053b0dcbedfdbb")
DIST_VERSIONS = {"torch": "2.10.0+das.opt1.dtk2604.2606161421.g91a580",
                 "transformers": "5.12.1", "ms-swift": "4.4.2"}
TORCH_INIT_SHA256 = "9edf6b378be77655e0641130e18edfc32d4415d9355cf027bef3eba54aeeecc9"
MOUNTED_PROVIDER_INIT = {
    "transformers": ("/minicpm-transformers/transformers/__init__.py",
                     "135ddabaeed9a78e2a40f5fd5ec948361b59650c96ce9222cba011826ee17632"),
    "swift": ("/swift-runtime/site/swift/__init__.py",
              "d345fd8f68077d11730ffe56747a52b1858550e8c21067ed55a1db2f79ab5caf"),
}


def check_runtime_versions(torch, distribution_version):
    need(str(torch.__version__) == "2.10.0", "EXACT_6041_TORCH_IMPORTED_MODULE_VERSION")
    need(distribution_version("torch") == DIST_VERSIONS["torch"], "EXACT_6041_TORCH_DISTRIBUTION_VERSION")
    need(torch.version.hip == "6.3.26113" and torch.version.cuda is None and
         torch.cuda.is_initialized() is False, "EXACT_6041_MASKED_HIP_WITH_NO_CUDA_CONTEXT")
    need(distribution_version("transformers") == DIST_VERSIONS["transformers"],
         "EXACT_6041_TRANSFORMERS_DISTRIBUTION_VERSION")
    need(distribution_version("ms-swift") == DIST_VERSIONS["ms-swift"],
         "EXACT_6041_SWIFT_DISTRIBUTION_VERSION")


def check_runtime_files(torch, load_module=importlib.import_module, pin=runtime.pin):
    module = Path(torch.__file__).resolve(strict=True)
    need(module.name == "__init__.py" and module.is_relative_to(Path("/usr")),
         "EXACT_6041_TORCH_CONTAINER_ORIGIN")
    pin(module, 107368, TORCH_INIT_SHA256)
    for name, (path, digest) in MOUNTED_PROVIDER_INIT.items():
        actual = Path(load_module(name).__file__).resolve(strict=True)
        need(actual == Path(path), "EXACT_6041_EXPLICIT_MOUNTED_PROVIDER_ORIGIN")
        pin(actual, 1 << 20, digest, exact=False)


def provider():
    from importlib.metadata import version
    import torch

    check_runtime_versions(torch, version)
    torch.cuda._lazy_init = deny
    check_runtime_files(torch)
    need(torch.cuda.is_initialized() is False, "EXACT_6041_GPU_CONTEXT_REMAINS_UNINITIALIZED")
    provider_path = Path(torch.utils.data.dataloader.__file__).resolve(strict=True)
    runtime.pin(provider_path, 250000, DATALOADER_PIN, exact=False)
    torch.set_num_threads(1)
    return torch, runtime.check_provider()

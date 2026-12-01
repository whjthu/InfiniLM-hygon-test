"""Derive one-variable VGGT follow-ups from the observed .6925 package."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


MANIFEST = "11296bedf03dc07d9288fe9e1eb8c8335b8e756970a7970cefec701e4aa93dac"
FAILURE = "1103606.6925"
CLEAN_POST = "1103606.6926"
LABEL = "vggt-cp10-cursor2-conv-n01-6a09aa1aeba3"


def pin(data):
    return {"bytes": len(data), "SHA256": sha256(data).hexdigest()}


def replace_once(text, before, after):
    if text.count(before) != 1:
        raise ValueError(f"Source anchor must occur once: {before}")
    return text.replace(before, after, 1)


def guest_source(text):
    before = "            self.worker.write(self.root / \"conv-intent.json\", self.pre)\n"
    after = '''            need(self.grant["pci"] == "0000:09:00.0"
                 and self.grant["boot"] == "117812eb-85c1-4a7a-81cc-c4aac7f3a9ed",
                 "EXACT_SAME_6925_DEVICE_AND_BOOT")
            need(list(value.shape) == [2, 3, 224, 224]
                 and list(value.stride()) == [150528, 1, 672, 3]
                 and value.dtype == torch.float32 and value.is_contiguous(memory_format=torch.channels_last)
                 and list(module.weight.shape) == [1024, 3, 14, 14]
                 and module.weight.dtype == torch.float32 and module.weight.is_contiguous()
                 and tuple(module.kernel_size) == tuple(module.stride) == (14, 14)
                 and tuple(module.padding) == (0, 0) and tuple(module.dilation) == (1, 1)
                 and module.groups == 1 and module.padding_mode == "zeros",
                 "EXACT_6925_CONV_OPERANDS_BEFORE_LAYOUT_CHANGE")
            contiguous = value.contiguous(memory_format=torch.contiguous_format)
            need(contiguous.is_contiguous() and contiguous.shape == value.shape
                 and contiguous.dtype == value.dtype and contiguous.device == value.device,
                 "EXACT_CONTIGUOUS_LAYOUT_CHANGE_ONLY")
            self.pre["experimental_variable"] = "input_contiguous_format_only"
            self.pre["attempt_input"] = tensor(torch, contiguous)
            self.worker.write(self.root / "conv-intent.json", self.pre)
'''
    text = replace_once(text, before, after)
    return replace_once(text, "output = original(*args, **kwargs)", "output = original(contiguous)")


def guest_fp32_source(text):
    text = guest_source(text)
    beginning = text.index("            contiguous = value.contiguous(memory_format=torch.contiguous_format)")
    end = text.index("            self.returned = True", beginning)
    return text[:beginning] + '''            with torch.autocast(device_type="cuda", enabled=False):
                need(not torch.is_autocast_enabled("cuda"), "EXACT_FP32_CONV_AUTOCAST_OFF")
                self.pre["experimental_variable"] = "conv_autocast_disabled_only"
                self.pre["attempt_input"] = tensor(torch, value)
                self.pre["attempt_autocast"] = dict(enabled=False, operand_dtype=str(value.dtype))
                self.worker.write(self.root / "conv-intent.json", self.pre)
                self.attempted = True
                output = original(value)
''' + text[end:]


def guest_home_source(text):
    text = guest_source(text)
    beginning = text.index("            contiguous = value.contiguous(memory_format=torch.contiguous_format)")
    end = text.index("            self.returned = True", beginning)
    return text[:beginning] + '''            home = self.root.parent / "miopen-diagnostic-home"
            need(Path(os.environ["HOME"]) == home and home.is_dir()
                 and not (os.statvfs(home).f_flag & os.ST_RDONLY)
                 and os.access(home, os.W_OK), "EXACT_WRITABLE_DIAGNOSTIC_HOME")
            need(torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16,
                 "EXACT_ORIGINAL_BF16_CONV_AUTOCAST")
            self.pre["experimental_variable"] = "process_home_only"
            self.pre["attempt_input"] = tensor(torch, value)
            self.pre["attempt_autocast"] = dict(enabled=True, operand_dtype="torch.bfloat16")
            self.worker.write(self.root / "conv-intent.json", self.pre)
            self.attempted = True
            output = original(value)
''' + text[end:]


def host_source(text, failure=FAILURE, clean_post=CLEAN_POST, label=LABEL):
    text = replace_once(text, 'release["kind"] == "owned_standby_terminal" and later_gpu',
                        'release["kind"] == "previous_diagnostic_terminal" and later_gpu')
    text = replace_once(text, 'and later_gpu[-1] == release["row"], "LATEST_GPU_RELEASE_NOT_EXACT_CURRENT_STANDBY")',
                        'and later_gpu[-1] == release["row"]\n'
                        '               and sum(row == release["post_row"] for row in records) == 1,\n'
                        '               "LATEST_DIAGNOSTIC_AND_CLEAN_POST_MUST_BOTH_MATCH_ACCOUNTING")')
    first = text.index('    demand(row[2:4] == ["COMPLETED", "0:0"], "RELEASE_WITNESS_DID_NOT_RETURN_CLEANLY")')
    last = text.index("\n\ndef exact_terminal_gpu", first)
    return text[:first] + f'''    post = release["post_row"]
    demand(release["kind"] == "previous_diagnostic_terminal"
           and row[:4] == [{failure!r}, {label + '-gpu'!r}, "FAILED", "1:0"]
           and len(post) == 9 and post[:4] == [{clean_post!r}, {label + '-post'!r}, "COMPLETED", "0:0"]
           and post[5] == DIAG_NODE and row[8] <= post[7] <= post[8]
           and set(row[6].split(",")) == {{"cpu=4", "gres/dcu=1", "mem=64G", "node=1"}}
           and set(post[6].split(",")) == {{"cpu=2", "mem=2G", "node=1"}},
           "EXACT_6925_FAILED_AND_6926_INDEPENDENT_CLEAN_POST")
''' + text[last:]


def host_home_source(text):
    text = host_source(text, "1103606.6936", "1103606.6937",
                       "vggt-cp10-cursor2-conv-n01-8005b0e83394")
    text = replace_once(text, "def container(root, run, *, extra=(), cpu=False):",
                        "def container(root, run, *, extra=(), cpu=False, diagnostic_home=False):")
    text = replace_once(text, '             + "exec " + shlex.join(["python3", "-B", "-u", *run]))',
                        '             + ("export HOME=/output/miopen-diagnostic-home; " if diagnostic_home else "")\n'
                        '             + "exec " + shlex.join(["python3", "-B", "-u", *run]))')
    text = replace_once(text, '    argv = container(root, ["/vggt-conv-diagnostic/guest.py",',
                        '    (root / "output/miopen-diagnostic-home").mkdir(mode=0o700)\n'
                        '    argv = container(root, ["/vggt-conv-diagnostic/guest.py",')
    return replace_once(text, 'request], extra=data)', 'request], extra=data, diagnostic_home=True)')


def derive(source, output, fp32=False, writable_home=False):
    raw = (source / "SOURCE_FILES.json").read_bytes()
    if sha256(raw).hexdigest() != MANIFEST:
        raise ValueError("Expected the exact manifest used for .6925")
    manifest = json.loads(raw)
    files = {name: (source / name).read_bytes() for name in manifest}
    if any(pin(data) != manifest[name] for name, data in files.items()):
        raise ValueError("Original runtime member changed")
    if fp32:
        host = lambda code: host_source(code, "1103606.6929", "1103606.6930",
                                        "vggt-cp10-cursor2-conv-n01-35264fb4767a")
        guest = guest_fp32_source
    elif writable_home:
        host, guest = host_home_source, guest_home_source
    else:
        host, guest = host_source, guest_source
    for name, transform in (("host.py", host), ("diagnostic/guest.py", guest)):
        code = transform(files[name].decode("utf8"))
        compile(code, name, "exec")
        files[name] = code.encode()
    manifest_bytes = (json.dumps({name: pin(data) for name, data in files.items()}, sort_keys=True) + "\n").encode()
    output.mkdir()
    for name, data in {**files, "SOURCE_FILES.json": manifest_bytes}.items():
        path = output / name
        path.parent.mkdir(exist_ok=True)
        with path.open("xb") as stream:
            stream.write(data)
    return pin(manifest_bytes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    arm = parser.add_mutually_exclusive_group()
    arm.add_argument("--fp32", action="store_true", help="Disable autocast only for the original Conv2d call")
    arm.add_argument("--writable-home", action="store_true", help="Change only the diagnostic process HOME")
    args = parser.parse_args()
    print(json.dumps(derive(args.source, args.output, args.fp32, args.writable_home), sort_keys=True))

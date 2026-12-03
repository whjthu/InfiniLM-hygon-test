"""Fetch four exact, bounded HTTP ranges from a pinned DeepSeek-V4-Pro shard."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re
from urllib.parse import parse_qs, urlsplit
from urllib.request import HTTPSHandler, HTTPRedirectHandler, Request, build_opener
import ssl

from check_primus_dtk_provider import read_pinned


REVISION = "b5968e9190ef611bbf34a7229255be88a0e937c1"
MANIFEST = "83dbd40ca0a80ca08e3ef6d27b1e7a7c3c342d6a35d763592b2faf1de174c6b2"
SHARD = "model-00002-of-00064.safetensors"
SHARD_SHA256 = "a2eba858e27f76c45c72be841904fdab61430038d10a6eb1315382c463edd05b"
SHARD_BYTES = 13874726024
HEADER_SHA256 = "b90fedfcdc1b220e05eaa4e48427d99638c9da8f31195217056af72917205ca9"
DATA_BASE = 8 + 259696
MIRROR_ROOT = "/api/v1/models/deepseek-ai/DeepSeek-V4-Pro/repo"
MIRROR_HOSTS = {"modelscope.cn", "cdn-lfs-cn-1.modelscope.cn"}
SYSTEM_CA_SHA256 = "a0a9885edfce047620854ee7bb4214dfc2a19d666b7fc2c9def6f439c69e7739"
ROW_BYTE_RANGES = {
    "expert_fp4.bin": (1190891032, 3584),
    "expert_e8m0.bin": (32210520, 224),
    "attention_fp8.bin": (1013157400, 7168),
    "attention_e8m0.bin": (32203704, 56),
}


class RedirectWithPins(HTTPRedirectHandler):
    def __init__(self, hosts: set[str]):
        self.hosts = hosts

    def check(self, url: str):
        parsed = urlsplit(url)
        if parsed.scheme != "https" or parsed.hostname not in self.hosts or parsed.username or parsed.password:
            raise ValueError("Unexpected or unsafe publisher/mirror route")

    def redirect_request(self, request, fp, code, message, headers, new_url):
        self.check(new_url)
        return super().redirect_request(request, fp, code, message, headers, new_url)


def check_mirror_binding(source: dict, evidence: dict) -> None:
    observed = evidence["shard_identity"]
    commit = observed["file_revision"]
    if (evidence["rc"] != 0 or evidence["weight_payload_bytes_read"] != 0
            or evidence["head_http_status"] != 200 or int(evidence["head_content_length"]) != SHARD_BYTES
            or evidence["head_accept_ranges"] != "bytes" or evidence["final_host"] != "cdn-lfs-cn-1.modelscope.cn"
            or observed["path"] != SHARD or observed["publisher_sha256"] != SHARD_SHA256
            or observed["bytes"] != SHARD_BYTES or not re.fullmatch(r"[0-9a-f]{40}", commit)):
        raise ValueError("The ModelScope file revision and HEAD evidence do not establish the exact source")
    endpoint = urlsplit(source["url"])
    if (endpoint.hostname != "modelscope.cn" or endpoint.path != MIRROR_ROOT
            or parse_qs(endpoint.query, strict_parsing=True) != {"Revision": [commit], "FilePath": [SHARD]}
            or set(source["allowed_hosts"]) != MIRROR_HOSTS
            or source["expected_etag"] != evidence["head_etag"]
            or not re.fullmatch(r'"[0-9A-F]+(?:-[0-9]+)?"', source["expected_etag"])):
        raise ValueError("The bound weight URL or ETag differs from the immutable publisher HEAD evidence")


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--source-binding", required=True, type=Path)
    parser.add_argument("--source-binding-sha256", required=True)
    parser.add_argument("--immutable-evidence", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--ca", required=True, type=Path)
    args = parser.parse_args()
    manifest = json.loads(read_pinned(args.manifest, MANIFEST))
    source = json.loads(read_pinned(args.source_binding, args.source_binding_sha256))
    assets = [entry for entry in manifest["assets"] if entry["filename"] == SHARD]
    if manifest["revision"] != REVISION or len(assets) != 1 or (assets[0]["sha256"], assets[0]["bytes"]) != (
        SHARD_SHA256, SHARD_BYTES
    ):
        raise ValueError("The official file identity no longer matches the bounded range plan")
    if (source["revision"], source["publisher_shard_sha256"], source["header_sha256"]) != (
        REVISION, SHARD_SHA256, HEADER_SHA256
    ) or not source["immutable_source_evidence_sha256"]:
        raise ValueError("The source binding does not pin the exact publisher-derived shard")
    evidence = json.loads(read_pinned(args.immutable_evidence, source["immutable_source_evidence_sha256"]))
    check_mirror_binding(source, evidence)
    route = RedirectWithPins(set(source["allowed_hosts"]))
    route.check(source["url"])
    read_pinned(args.ca, SYSTEM_CA_SHA256)
    opener = build_opener(HTTPSHandler(context=ssl.create_default_context(cafile=str(args.ca))), route)
    args.output.mkdir(mode=0o700, exist_ok=False)
    receipt = {"revision": REVISION, "publisher_shard_sha256": SHARD_SHA256, "header_sha256": HEADER_SHA256,
               "source_binding_sha256": args.source_binding_sha256, "row": 0, "rows": {}}
    for file, (offset, count) in ROW_BYTE_RANGES.items():
        start = DATA_BASE + offset
        end = start + count - 1
        req = Request(source["url"], headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity",
                                              "If-Match": source["expected_etag"]})
        with opener.open(req, timeout=15) as response:
            route.check(response.geturl())
            if (response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{SHARD_BYTES}"
                    or response.headers.get("Content-Length") != str(count)):
                raise ValueError("Source refused the exact byte range")
            if response.headers.get("ETag") != source["expected_etag"]:
                raise ValueError("Source ETag differs from the pinned immutable publisher object")
            data = response.read(count + 1)
        if len(data) != count:
            raise ValueError("Short or extended publisher range response")
        with (args.output / file).open("xb") as stream:
            stream.write(data)
        receipt["rows"][file] = {"sha256": sha256(data).hexdigest(), "bytes": count, "start": start, "end": end}
    with (args.output / "receipt.json").open("x", encoding="utf-8") as f:
        json.dump(receipt, f, sort_keys=True)
        f.write("\n")
    print(json.dumps({"receipt_sha256": sha256((args.output / "receipt.json").read_bytes()).hexdigest(),
                      "payload_bytes": sum(x["bytes"] for x in receipt["rows"].values()), "range_count": 4},
                     sort_keys=True))


if __name__ == "__main__":
    main()

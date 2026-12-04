"""Bind one official Pro shard to the shared-download runner with publisher equality."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re
import ssl
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPSHandler, Request, build_opener

from acquire_public_training_data import AllowRedirect


MODEL = "deepseek-ai/DeepSeek-V4-Pro"
REVISION = "b5968e9190ef611bbf34a7229255be88a0e937c1"
MANIFEST = "83dbd40ca0a80ca08e3ef6d27b1e7a7c3c342d6a35d763592b2faf1de174c6b2"
CA_SHA256 = "a0a9885edfce047620854ee7bb4214dfc2a19d666b7fc2c9def6f439c69e7739"
PUBLIC_HOSTS = {"modelscope.cn", "cdn-lfs-cn-1.modelscope.cn"}
ROOT = f"https://modelscope.cn/api/v1/models/{MODEL}/repo"
FILES = ROOT + "/files?Revision=master&Recursive=true"


def publisher_binding(official, mirror):
    if (official["model"]!=MODEL or official["revision"]!=REVISION or len(official["assets"])!=64
            or official["weight_file_bytes"]!=864721029744):
        raise ValueError("Wrong original model, revision or scope")
    files={row["Path"]:row for row in mirror["Data"]["Files"] if row.get("Path","").endswith(".safetensors")}
    if len(files)!=64 or set(files)!={item["filename"] for item in official["assets"]}:
        raise ValueError("Public mirror has a different checkpoint roster")
    for expected in official["assets"]:
        source=files[expected["filename"]]
        if (source["Sha256"]!=expected["sha256"] or source["Size"]!=expected["bytes"]
                or not re.fullmatch(r"[0-9a-f]{40}",source["Revision"])):
            raise ValueError("Public mirror content differs from the immutable publisher manifest")
    return files


def prepare(manifest_path, ca_file, number):
    original=manifest_path.read_bytes()
    if sha256(original).hexdigest()!=MANIFEST or sha256(ca_file.read_bytes()).hexdigest()!=CA_SHA256:
        raise ValueError("Missing publisher manifest or original approved CA")
    pinned=json.loads(original)
    connector=build_opener(AllowRedirect(PUBLIC_HOSTS),HTTPSHandler(context=ssl.create_default_context(cafile=str(ca_file))))
    if not 1<=number<=64:
        raise ValueError("Choose exactly one shard")
    with connector.open(Request(FILES,headers={"Accept-Encoding":"identity"}),timeout=12) as result:
        raw=result.read(2*1024*1024+1)
    if len(raw)>2*1024*1024:
        raise ValueError("Unexpected unbounded mirror listing")
    mirror=publisher_binding(pinned,json.loads(raw))
    filename=f"model-{number:05d}-of-00064.safetensors"
    expected,=(asset for asset in pinned["assets"] if asset["filename"]==filename)
    selected=mirror[filename]
    url=ROOT+"?"+urlencode({"Revision":selected["Revision"],"FilePath":filename})
    with connector.open(Request(url,method="HEAD",headers={"Accept-Encoding":"identity"}),timeout=12) as result:
        etag=result.headers.get("ETag","")
        if (result.status!=200 or int(result.headers["Content-Length"])!=expected["bytes"]
                or result.headers.get("Accept-Ranges")!="bytes" or urlsplit(result.geturl()).hostname not in PUBLIC_HOSTS
                or not re.fullmatch(r'"[0-9A-Fa-f]+(?:-[0-9]+)?"',etag)):
            raise ValueError("Immutable mirror does not prove a length-pinned resumable source")
    asset={**expected,"url":url,"allowed_hosts":sorted(PUBLIC_HOSTS),"etag":etag}
    tiny=0
    with connector.open(Request(url,headers={"Accept-Encoding":"identity","Range":"bytes=0-7","If-Match":etag}),
                        timeout=12) as result:
        if (result.status!=206 or result.headers.get("Content-Range")!=f"bytes 0-7/{expected['bytes']}"
                or result.headers.get("ETag")!=etag):
            raise ValueError("Mirror refused one exact bound header prefix")
        prefix=result.read(9)
        if len(prefix)!=8 or not 0<int.from_bytes(prefix,"little")<(1<<22):
            raise ValueError("Not a bounded safetensors header prefix")
        tiny=int.from_bytes(prefix,"little")
    return {"assets":[asset],"revision":REVISION,"official_manifest_sha256":MANIFEST,
            "mirror_tree_sha256":sha256(raw).hexdigest(),"matched_mirror_objects":64,
            "mirror_file_revision":selected["Revision"],"range_header_bytes":8,"safetensors_header_bytes":tiny}


def main():
    parser=ArgumentParser(description=__doc__)
    for argument in ("manifest","ca_file","output"):
        parser.add_argument(argument,type=Path,metavar=argument.replace("_","-"))
    parser.add_argument("--number",required=True,type=int)
    args=parser.parse_args()
    plan=prepare(args.manifest,args.ca_file,args.number)
    with args.output.open("x",encoding="utf-8",newline="\n") as stream:
        print(json.dumps(plan,sort_keys=True,allow_nan=False),file=stream)


if __name__=="__main__":
    main()

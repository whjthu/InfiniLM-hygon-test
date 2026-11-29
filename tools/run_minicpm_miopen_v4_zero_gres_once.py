"""Run the single published MiniCPM MIOpen mount-and-flock probe on n19."""
import argparse
from base64 import b64encode
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import re

from stage_sdxl_official_text_encoder import LOCAL, document, save, send, transport


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "code/bw1000/training-minicpm-off-native-ordered-adamw-private-miopen-v4"
CLAIM = ROOT / "coordination/tasks/training-minicpm-miopen-v4-n19-zero-gres-v1.json"
MF = "bb47e74a85630f1d80946c3e698cf1c509a549b9e267e5442d6a999c976c9257"
SMALL = ("qualify.py", "miopen_route.py", "cache_route.py", "mount_observation.py", "private_lock.py")

GUEST = r"""
from base64 import b64decode
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import time
import traceback

ROOT = Path('/public/home/aclsylqidf/hygon-inference-refactor-20261014')
PARENT, NODE = '1103606', 'f13r1n19'
ENV = {**os.environ, 'TZ':'UTC', 'LC_ALL':'C', 'SLURM_TIME_FORMAT':'standard'}
COLS = 'JobIDRaw,JobName%128,State,ExitCode,ElapsedRaw,NodeList,AllocTRES,Start,End'
def put(path, value):
    with path.open('xb') as stream:
        stream.write(value)
        stream.flush()
        os.fsync(stream.fileno())
def wire(value):
    return (json.dumps(value, sort_keys=True, allow_nan=False)+'\n').encode()
def pin(path, cap):
    s = path.lstat()
    assert stat.S_ISREG(s.st_mode) and path.resolve(strict=True) == path and s.st_uid == os.getuid()
    with path.open('rb') as stream:
        value = stream.read(cap+1)
    assert len(value) == s.st_size <= cap and path.lstat().st_mtime_ns == s.st_mtime_ns
    return value, dict(bytes=len(value), SHA256=sha256(value).hexdigest())
def run(argv):
    p = subprocess.run(argv, env=ENV, check=True, capture_output=True, timeout=12)
    assert len(p.stdout) < 1<<20
    return p.stdout.decode('utf-8').splitlines()
body = json.load(sys.stdin)
out = dict(request=REQUEST, rc=9, zero_GRES_only=True, attempted_step=False)
ticket = None
try:
    claim = b64decode(body['claim'],validate=True)
    assert sha256(claim).hexdigest() == CLAIM_SHA
    spec = json.loads(claim)
    assert spec['probe_request'] == SCOPE and spec['transport_request'] == REQUEST and spec['source_manifest_SHA256']==MF
    assert (spec['parent'],spec['node'],spec['DCU'],spec['GPU_GO'],spec['training_GO']) == (PARENT,NODE,0,False,False)
    assert os.getuid()==154459 and not any(os.environ.get(k) for k in ('SLURM_OVERLAP','SRUN_OVERLAP'))
    names=set(body['source'])
    assert names==set(FILES)
    files={k:b64decode(body['source'][k],validate=True) for k in names}
    assert sha256(files['SOURCE_FILES.json']).hexdigest()==MF
    manifest=json.loads(files['SOURCE_FILES.json'])['files']
    for k in names-{'SOURCE_FILES.json'}:
        raw=files[k]
        assert 0<len(raw)<=32768 and manifest[k]=={'bytes':len(raw),'SHA256':sha256(raw).hexdigest()}
    line,=run(['scontrol','show','job',PARENT,'-o'])
    fields=dict(v.split('=',1) for v in line.split() if '=' in v)
    assert fields['JobState']=='RUNNING' and fields['UserId'].endswith('('+str(os.getuid())+')')
    assert 'gres/dcu=320' in fields['AllocTRES'].split(',')
    nodes=run(['scontrol','show','hostnames',fields['NodeList']])
    assert len(set(nodes))==len(nodes)==40 and NODE in nodes
    label='minicpm-miopen-v4-zero-gres-'+SCOPE[:12]
    probe=ROOT/'incoming'/('miopen-off-order2-zero-gres-'+SCOPE)
    home=ROOT/'incoming'/('miopen-off-order2-zero-gres-source-'+SCOPE)
    current='2026-11-29T00:00:00'
    def accounting():
        return [r for line in run(['sacct','-j',PARENT,'-S',current,'-nP','-o',COLS])
                if len(r:=line.split('|'))==9 and r[1]==label]
    assert not os.path.lexists(probe) and not accounting()
    home.mkdir(mode=0o700)
    ticket=home
    put(home/'intent.json',wire(dict(request=REQUEST,scope=SCOPE,publication=PUBLICATION,claim_SHA256=CLAIM_SHA,DCU=0)))
    for k,data in files.items():
        put(home/k,data)
    args=['srun','--threads=1','--jobid='+PARENT,'--job-name='+label,'--exact','--immediate=5',
          '--nodes=1','--ntasks=1','--nodelist='+NODE,'--cpus-per-task=1','--mem=2048M','--gres=none',
          '--time=00:02:00','--kill-on-bad-exit=1','/usr/local/python3.12/bin/python3','-B',str(home/'qualify.py'),
          '--request',SCOPE,'--manifest-sha',MF]
    with (home/'stdout.log').open('xb') as stdout,(home/'stderr.log').open('xb') as stderr:
        out['attempted_step']=True
        out['child_rc']=subprocess.run(args,env=ENV,stdout=stdout,stderr=stderr,timeout=110).returncode
    for delay in (0,.4,.8,1,1.5,2):
        time.sleep(delay)
        rows=accounting()
        if len(rows)==1 and rows[0][2] not in {'RUNNING','PENDING','COMPLETING'}:break
    out['accounting']=rows
    out['source_logs']={k:pin(home/k,32768)[1] for k in ('stdout.log','stderr.log')}
    result=probe/'result.json'
    if result.is_file():
        raw, result_pin=pin(result,65536)
        val=json.loads(raw)
        assert val['request']==SCOPE and len(rows)==1 and val['step']==rows[0][0]
        assert rows[0][5:7]==[NODE,'cpu=1,mem=2G,node=1'] and val['original_GPU']==0
        out.update(report=val,report_pin=result_pin,
          passed=(out['child_rc']==0 and rows[0][2:4]==['COMPLETED','0:0'] and val.get('passed') is True))
    if not out.get('passed'):
        texts=[]
        for path in (home/'stderr.log',probe/'stderr.log'):
            if path.is_file():
                texts.append(pin(path,32768)[0].decode('utf-8','replace'))
        out['failure_markers']=[k for k in ('Read-only file system','does not exist','Resource temporarily unavailable',
          'EXACT_N19_NUMBERED_CGROUP','EXACT_PRIVATE_MIOPEN','mount','No such file or directory') if any(k in t for t in texts)]
    out['rc']=0
except Exception as exc:
    out.update(error_type=type(exc).__name__,error_SHA256=sha256(str(exc).encode()).hexdigest(),
          frames=[(f.name,f.lineno) for f in traceback.extract_tb(exc.__traceback__)][-6:])
if ticket is not None:
    put(ticket/'terminal.json',wire(out))
print(wire(out).decode(),end='',flush=True)
"""


def pack(claim_sha, publication):
    raw = CLAIM.read_bytes()
    if sha256(raw).hexdigest() != claim_sha or not re.fullmatch(r"[a-f0-9]{40}", publication):
        raise ValueError("Expected a published exact qualification")
    claim = json.loads(raw)
    source_manifest = (PACKAGE / "SOURCE_FILES.json").read_bytes()
    if sha256(source_manifest).hexdigest() != claim["review_source_manifest_SHA256"]:
        raise ValueError("Published review manifest differs")
    for name, pin in json.loads(source_manifest)["files"].items():
        data = (PACKAGE / name).read_bytes()
        if pin != {"bytes": len(data), "SHA256": sha256(data).hexdigest()}:
            raise ValueError("Reviewed source member differs")
    spec = importlib.util.spec_from_file_location("frozen_miopen_v4_bundle", PACKAGE / "bundle.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    files = module.render()
    if sha256(files["SOURCE_FILES.json"]).hexdigest() != MF:
        raise ValueError("Target package differs")
    names = (*SMALL, "SOURCE_FILES.json")
    body = document({"claim": b64encode(raw).decode(), "source": {k: b64encode(files[k]).decode() for k in names}})
    request, scope = claim["transport_request"], claim["probe_request"]
    if not all(re.fullmatch(r"[a-f0-9]{32}", k) for k in (request, scope)) or request == scope:
        raise ValueError("Qualification requires different fresh transport and probe identities")
    program = (f"REQUEST={request!r}\nSCOPE={scope!r}\nPUBLICATION={publication!r}\nCLAIM_SHA={claim_sha!r}\n"
               f"MF={MF!r}\nFILES={names!r}\n" + GUEST)
    compile(program, "<numbered qualification>", "exec")
    return request, program, body


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--claim-sha", required=True)
    parser.add_argument("--publication", required=True)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    request, program, body = pack(args.claim_sha, args.publication)
    if args.check_only:
        print(json.dumps({"request":request, "program_SHA256":sha256(program.encode()).hexdigest(),
                          "data_SHA256":sha256(body).hexdigest(),"data_bytes":len(body)},sort_keys=True))
        return 0
    loc = LOCAL / ("minicpm-miopen-v4-zero-gres-original-" + request)
    observed = send(transport(), request=request, program=program, data=body,
                    send_token=loc.with_name(loc.name + "-send.json"), authority_seconds=22, outcome_seconds=180)
    save(loc.with_suffix(".json"), document(observed))
    print(json.dumps({k: observed[k] for k in ("request", "remote_outcome", "response")}, sort_keys=True), flush=True)
    return int(observed["remote_outcome"] != "RESPONSE_OBSERVED" or observed["response"]["rc"] != 0)


if __name__ == "__main__":
    raise SystemExit(main())

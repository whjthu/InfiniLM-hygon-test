from base64 import b64decode
from hashlib import sha256
from pathlib import Path
import json,os,subprocess,sys,time
r=Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014/results")
def digest(b):return sha256(b).hexdigest()
def wire(v):return (json.dumps(v,sort_keys=True,allow_nan=False)+"\n").encode()
def put(p,data):
 with open(p,"xb",opener=lambda path,flags: os.open(path,flags,0o600)) as f:
  f.write(data);f.flush();os.fsync(f.fileno())
 return digest(data)
def execute():
    packet=json.load(sys.stdin)
    body=b64decode(packet["claim"],validate=True)
    alias=b64decode(packet["alias"],validate=True)
    assert os.getuid()==154459 and digest(body)==CLAIM_SHA
    c=json.loads(body)
    assert c["schema"]=="bw1000.training.gemma-vizwiz-v5-production-cp3-once.v1"
    assert c["transport_request"]==REQUEST and c["request"]!=REQUEST and c["node"]=="f13r1n12" and c["parent"]=="1103606"
    assert c["planned_forward_occurrences"]==96 and c["expected_checkpoint_step"]==3 and c["world_size"]==8
    assert digest(alias)==c["authority_alias_proof_SHA256"]
    stage=r/c["source_stage"]
    assert digest((stage/"SOURCE_FILES.json").read_bytes())==c["keeper_manifest_SHA256"]
    root=r/("training-gemma-vizwiz-native-three-"+c["request"])
    assert not os.path.lexists(root) and not os.path.lexists(root.with_name(root.name+"-authority"))
    once=r/("gemma-vizwiz-v5-keeper-once-"+c["request"])
    once.mkdir(mode=0o700)
    release=once/"release.json"; release_sha=put(release,wire(c["holder_handoff"]))
    overlay=once/"overlay-proof.json"; overlay_sha=put(overlay,wire(c["overlay_proof"]))
    alias_path=once/"alias-proof.json"; put(alias_path,alias)
    started=time.time()
    grant=dict(request=c["request"],parent=c["parent"],node=c["node"],label="gemma-vizwiz-native-three-persistent-cp3-v5-"+c["request"][:12],
      port=c["port"],input_binding_SHA256="f0c398942d8512e01053fde3a33818a6dba97d9e5c345855069eda3ee89680d5",
      compute_manifest_SHA256=c["compute_manifest_SHA256"],preflight_result_SHA256="104296dfbeba60f8b45bb270cb0855acbfeaeac018eeb542477b66cea42f186c",
      independent_preflight_SHA256="3a1db28111c92e63f10ddebad6a332c7f98495f87e1fe1d0970292e13902be38",
      holder_release_SHA256=release_sha,keeper_manifest_SHA256=c["keeper_manifest_SHA256"],
      source_publication=c["code_publication"],claim_publication=PUBLICATION,authority_alias_proof_SHA256=c["authority_alias_proof_SHA256"],
      overlay_preflight_SHA256=overlay_sha,root_GO=True,ordinary_excluded=True,single_gpu_attempt=True,
      issued_epoch=started,valid_until=started+2440)
    grant_path=once/"grant.json"; grant_sha=put(grant_path,wire(grant))
    argv=["/usr/local/python3.12/bin/python3","-I","-S","-B",str(stage/"keeper.py"),"run","--manifest-sha",c["keeper_manifest_SHA256"],
     "--overlay-proof",str(overlay),"--alias-proof",str(alias_path),"--grant",str(grant_path),"--grant-sha",grant_sha,
     "--release",str(release),"--release-sha",release_sha]
    put(once/"intent.json",wire(dict(request=REQUEST,scope=c["request"],claim_SHA256=CLAIM_SHA,issued_epoch=started)))
    with (once/"stdout.log").open("xb") as out,(once/"stderr.log").open("xb") as err:
     p=subprocess.Popen(argv,cwd="/",stdin=subprocess.DEVNULL,stdout=out,stderr=err,start_new_session=True)
     try:
      ticks=int((Path("/proc")/str(p.pid)/"stat").read_text().rsplit(")",1)[-1].split()[19])
     except FileNotFoundError:
      ticks=None
     result=dict(request=REQUEST,scope=c["request"],keeper_PID=p.pid,keeper_startticks=ticks,initial_rc=p.poll(),
                 owner_start_epoch=started,claim_publication=PUBLICATION)
     put(once/"launch.json",wire(result))
    print(json.dumps(result))


if __name__ == '__main__':
    execute()

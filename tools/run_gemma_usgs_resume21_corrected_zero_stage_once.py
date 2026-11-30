"""Run the claimed Gemma CPU stage through the authenticated payload carrier.

The carrier binds REQUEST and PUBLICATION to the original invocation.
"""

import json, os, re, shlex, subprocess, time
from hashlib import sha256
from pathlib import Path
R=Path('/public/home/aclsylqidf/hygon-inference-refactor-20261014')
scope='14e39eff7c604b4ca6fa80e5e6aea8aa'
source_scope='5af43734e2974e1b82247498d3f894ba'
base=R/'incoming'/('training-gemma-usgs72-resume21-owner-stage-'+scope)
root=R/'results'/('training-gemma-usgs72-resume21-light-'+scope)
parent,node='1103606','f13r1n12'
label='gemma-usgs72-resume21-'+scope[:12]+'-stage'
owner_sha='b6f2fb0f55f937a10c13cf2d4465659d5c90d421a932e33cf2eaa6b10633703b'
port=49353
env=dict(os.environ,TZ='UTC',LC_ALL='C')
def check(ok,msg):
    if not ok: raise ValueError(msg)
def run(argv,maximum=12):
    return subprocess.run(argv,env=env,stdin=subprocess.DEVNULL,capture_output=True,timeout=maximum)
def stdout(argv):
    p=run(argv)
    check(p.returncode==0,'REQUIRED_SCHEDULER_QUERY_FAILED')
    return p.stdout.decode().strip()
def save(p,v):
    with p.open('x') as f:
        json.dump(v,f,sort_keys=True)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
def digest(path):
    return sha256(path.read_bytes()).hexdigest()
def rows():
    res=stdout(['sacct','-nP','-j',parent,'-S','2026-11-29T00:00:00','-o','JobIDRaw,JobName%100,State,ExitCode,ElapsedRaw,NodeList,AllocTRES,Start,End'])
    return [s.split('|') for s in res.splitlines() if '|'+label+'|' in s and re.match(parent+r'\.[0-9]+\|',s)]
def body():
    check(os.geteuid()==154459,'WRONG_PROJECT_UID')
    previous=base.with_name('training-gemma-usgs72-resume21-owner-stage-'+source_scope)
    log=json.loads((previous/'stage-launch-outcome.json').read_bytes())
    check(log['stage_rc']==2 and log['stage']['code']=='EXACT_EFFECTIVE_READONLY_BIND' and log['GPU_steps']==0,'INCORRECT_ORIGINAL_FAILURE')
    check(not base.exists() and not root.exists() and not rows(),'CORRECTED_SCOPE_ALREADY_USED')
    base.mkdir(mode=0o700)
    for folder,pin in (('owner',owner_sha),('light','acece24b93f645c3b4236c266e632bc866a535b83652befb7fde598547a9d539'),('keeper','99e67399eb5f33b3bad824b897a4de7e81d878f0dde55166da7b9283ed8cb703')):
        manifest=(previous/folder/'SOURCE_FILES.json').read_bytes()
        check(sha256(manifest).hexdigest()==pin,'REUSE_SOURCE_MANIFEST_MISMATCH')
        members=json.loads(manifest)
        check(1<=len(members)<=7,'REUSE_SOURCE_MANIFEST_SIZE')
        target=base/folder
        target.mkdir(mode=0o700)
        for name,entry in members.items():
            check(re.fullmatch(r'[a-zA-Z0-9_.-]+',name) and name not in ('.','..') and isinstance(entry['bytes'],int) and 0<entry['bytes']<=128<<10,'REUSE_SOURCE_MEMBER_NAME_OR_SIZE')
            item=previous/folder/name
            check(item.is_file() and not item.is_symlink() and item.stat().st_size==entry['bytes'],'REUSE_SOURCE_MEMBER_IDENTITY')
            raw=item.read_bytes()
            check(sha256(raw).hexdigest()==entry['SHA256'],'REUSE_SOURCE_MEMBER_HASH')
            with (target/name).open('xb') as out:
                out.write(raw)
        with (target/'SOURCE_FILES.json').open('xb') as out:
            out.write(manifest)
    raw=(previous/'context.py').read_bytes()
    check(len(raw)<64<<10 and sha256(raw).hexdigest()=='df412bb2982914fb47705a7a90b4a0bf340e6e5551595e754caa474eee6eed76','REUSE_CONTEXT_HASH')
    with (base/'context.py').open('xb') as out:
        out.write(raw)
    check(digest(base/'owner/SOURCE_FILES.json')==owner_sha and digest(base/'light/SOURCE_FILES.json')=='acece24b93f645c3b4236c266e632bc866a535b83652befb7fde598547a9d539' and digest(base/'keeper/SOURCE_FILES.json')=='99e67399eb5f33b3bad824b897a4de7e81d878f0dde55166da7b9283ed8cb703' and digest(base/'context.py')=='df412bb2982914fb47705a7a90b4a0bf340e6e5551595e754caa474eee6eed76','TARGET_SOURCE_MISMATCH')
    control=stdout(['scontrol','show','job',parent,'--oneliner'])
    fields=dict(f.split('=',1) for f in control.split() if '=' in f)
    check(fields.get('JobId')==parent and fields.get('JobState')=='RUNNING' and fields.get('UserId','').endswith('(154459)') and node in stdout(['scontrol','show','hostnames',fields['NodeList']]).splitlines(),'TARGET_PARENT_OR_NODE_CHANGED')
    current=stdout(['squeue','--steps','-h','-j',parent,'-o','%i|%j'])
    check(not root.exists() and not rows() and not any(v.endswith('|'+label) for v in current.splitlines()),'ORIGINAL_SCOPE_NO_LONGER_UNSTARTED')
    res=R/'results'
    original=res/'training-gemma-usgs72-fresh-initial-domain25-v1'
    protected=(base,original,R/'incoming/training-gemma-usgs72-fresh-initial-domain25-v1-source',res/'training-gemma-original-model-v1',res/'training-gemma-usgs-render72-native-CPU-v1/data/train/media',res/'gemma-cp20-actual-original-accounting-correction-c8c5d73277c44ad4bffe402e0afe39d6.json')
    mounts=[(p,p,'ro') for p in protected]
    mounts.extend([(res,res,'rw'),(res/'training-vlm-swift-offline-runtime-v1','/swift-runtime','ro'),(res/'training-minicpm-hygon-processor-r2/cpu/runtime-site','/minicpm-transformers','ro'),('/usr/local/hyhal','/opt/hyhal','ro')])
    # Bind the writable results parent first, then the protected child paths.
    mounts.sort(key=lambda m: m[2]!='rw')
    guest=['python3','-B','-u',str(base/'owner/owner.py'),'stage','--request',scope,'--port',str(port),'--manifest-sha',owner_sha,'--light',str(base/'light'),'--context',str(base/'context.py'),'--budget','150']
    shell='set -euo pipefail; umask 077; ulimit -c 0; source /opt/dtk/env.sh; export CUDA_VISIBLE_DEVICES=-1 HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/minicpm-transformers:/swift-runtime/site; exec '+shlex.join(guest)
    argv=['srun','--threads=1','--jobid='+parent,'--job-name='+label,'--exact','--immediate=5','--nodes=1','--ntasks=1','--nodelist='+node,'--cpus-per-task=2','--mem=8192M','--gres=none','--time=00:03:00','--kill-on-bad-exit=1','/public/software/apps/apptainer/1.3.4/bin/apptainer','exec','--no-mount','home,cwd','--pwd','/']
    for src,dst,mode in mounts:
        argv+=['--bind',f'{src}:{dst}:{mode}']
    argv += [str(R/'containers/dtk26-sandbox-r1'),'/bin/bash','--noprofile','--norc','-c',shell]
    save(base/'stage-launch-once.json',dict(request=scope,transport_request=REQUEST,epoch=time.time(),parent=parent,node=node,port=port,label=label,cpus=2,memory_MiB=8192,gpus=0,publication=PUBLICATION,command_SHA256=sha256(json.dumps(argv).encode()).hexdigest()))
    p=run(argv,185)
    text={}
    try:
        text=json.loads(p.stdout.decode().strip().splitlines()[-1])
    except (ValueError,IndexError):
        pass
    compact={k:text[k] for k in ('passed','code','phase','errno','exception_type','detail_SHA256','stage_step','stage_SHA256','cp20_verified_files','cp20_verified_bytes','original_exposures','effective_framework_files','GPU_GO','training_ready') if k in text}
    evidence=dict(request=scope,stage_rc=p.returncode,stage=compact,stdout_SHA256=sha256(p.stdout).hexdigest(),stderr_SHA256=sha256(p.stderr).hexdigest(),stderr_bytes=len(p.stderr),GPU_steps=0)
    if p.returncode==0 and text.get('passed') is True and re.fullmatch('[a-f0-9]{64}',text.get('stage_SHA256','')) and digest(root/'stage/complete.json')==text['stage_SHA256']:
        argv2=['/usr/local/python3.12/bin/python3','-I','-S','-B',str(base/'owner/owner.py'),'mount-preflight','--request',scope,'--stage-sha',text['stage_SHA256'],'--manifest-sha',owner_sha,'--out',str(root/'stage/login-mount-preflight.json')]
        p2=run(argv2,15)
        try:
            st=json.loads(p2.stdout.decode().strip().splitlines()[-1])
        except (ValueError,IndexError):
            st={}
        evidence['static']={k:st.get(k) for k in ('passed','preflight_SHA256','code','exception_type','errno')}
        evidence['static']['rc']=p2.returncode
        evidence['static']['scope']='frozen mount matrix only; effective GPU argv requires its own corrected mount validation'
    allrows=[]
    for _ in range(10):
        allrows=rows()
        if any(row[2:4]==['COMPLETED','0:0'] for row in allrows) or any(row[2] in ('FAILED','TIMEOUT','CANCELLED') for row in allrows):
            break
        time.sleep(.6)
    evidence['accounting']=allrows
    evidence['GPU_GO']=False
    save(base/'stage-launch-outcome.json',evidence)
    return evidence
try:
    result=body()
except (ValueError,FileNotFoundError,FileExistsError,subprocess.TimeoutExpired) as e:
    result=dict(error=type(e).__name__,code=str(e) if re.fullmatch('[A-Z0-9_]+',str(e)) else None,existing_intent=(base/'stage-launch-once.json').exists(),stage_namespace_present=root.exists(),GPU_GO=False)
result['request']=REQUEST
print(json.dumps(result))

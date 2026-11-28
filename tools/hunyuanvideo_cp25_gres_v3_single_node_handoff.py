REQUEST = globals().get("REQUEST")
from pathlib import Path
from hashlib import sha256
import os,sys,subprocess,re,json,time,fcntl
os.environ.update(TZ='UTC',LC_ALL='C',PYTHONDONTWRITEBYTECODE='1')
os.umask(0o077)
node,parent='f13r3n14','1103606'
scope='27c9b065d45e4beaa1ed52dbeded7c83'
label='t09-abo-4560-single-dcu-reload-v1-'+scope[:12]
r=Path('/public/home/aclsylqidf/hygon-inference-refactor-20261014')
res=r/'results'
w=r/'incoming'/('t09-abo-4560-single-dcu-reload-v1-'+scope)
host='/usr/local/python3.12/bin/python3'
col='JobIDRaw,JobName%120,State,ExitCode,ElapsedRaw,NodeList,AllocTRES,Start,End'
old='1103606.5451'
old_scope='c3e5e5642af4aa17d52a8e75c0586788'
old_label='training80-dcu-standby-c3e5e5642af4-f13r3n14'
args=json.load(sys.stdin)
assert re.fullmatch('[0-9a-f]{40}',args['publication']) and re.fullmatch('[0-9a-f]{64}',args['stage_sha'])
assert os.getuid()==154459
def pin(raw):return sha256(raw).hexdigest()
def read(path,expected=None):
 assert path.resolve(strict=True)==path and 0<path.stat().st_size<256<<10
 raw=path.read_bytes()
 if expected is not None:assert pin(raw)==expected
 return raw
def write(path,x):
 raw=(json.dumps(x,sort_keys=True,allow_nan=False)+'\n').encode()
 with path.open('xb') as f:
  f.write(raw);f.flush();os.fsync(f.fileno())
 return pin(raw)
precert=json.loads(read(w/'root-stage.json',args['stage_sha']))
assert precert['publication']==args['publication'] and precert['request']==scope
assert precert['source_SHA256']=='2e4e92bd6d9210560989c346e148c338990e9af965e75be6becc1601d6126975'
read(w/'observer/observe.py',precert['source_SHA256'])
manifest=json.loads(read(w/'src/SOURCE.json',precert['manifest_SHA256']))['files']
for n,s in manifest.items():assert len(read(w/'src'/n,s['SHA256']))==s['bytes']
folder=res/('training80-dcu-standby-'+old_scope)/node
o=json.loads(read(folder/'worker.json','10addb73f34f160d0861110cc1de3e93da095459fb556d301d123f7d12bff67e'))
e=json.loads(read(folder/'expected.json','7f35ab1ea003327f68403bbeb35eff8616763b3a2b9cab7a373b80cc16603954'))
assert o['node']==e['node']==node and o['step']==old and e['request']==old_scope and e['parent']==parent
assert e['label']==old_label and o['synthetic'] is True and len(set(o['pci']))==8 and set(o['pci'])==set(e['pci'])
pcis=sorted(o['pci'])
query_source = read(w/'scheduler.py', 'f1aec063a9304b0c0e1e5133c67c10d3c8139b37df7c7cc749d8833c4bb87b96')
query_api = {"__name__": "checked_scheduler"}
exec(compile(query_source, "scheduler.py", "exec"), query_api)
scheduler_trace = []

def query(*args):
 return query_api["read_lines"](args, witness=scheduler_trace.append)
def keys(line):return dict(x.split('=',1) for x in line.split() if '=' in x)
def account(handle=None,by_label=None):
 if handle is None:handle=parent
 return [t for l in query('sacct','-nP','-j',handle,'-o',col) if len(t:=l.split('|'))==9 and (t[1]==by_label if by_label else t[0]==handle)]
def owners():
 [p]=list(map(keys,query('scontrol','show','job',parent,'--oneliner')))
 assert p['JobId']==parent and p['JobState']=='RUNNING' and p['UserId'].endswith(f'({os.getuid()})') and 'gres/dcu=320' in p['AllocTRES'].split(',')
 known={}
 def covers(x):
  if x not in known:known[x]=[x] if re.fullmatch(r'f\d+r\d+n\d+',x) else query('scontrol','show','hostnames',x)
  return node in known[x]
 assert covers(p['NodeList'])
 active={}
 for row in map(keys,query('scontrol','show','step',parent,'--oneliner')):
  if re.fullmatch(parent+r'\.\d+',row['StepId']) and covers(row['NodeList']):active[row['StepId']]=row['Name']
 for line in query('squeue','--steps','-h','-j',parent,'-o','%i|%N'):
  sid,nodes=line.split('|',1)
  if re.fullmatch(parent+r'\.\d+',sid) and nodes and covers(nodes):active.setdefault(sid,None)
 return active
def release_holder():
 [before]=account(old)
 assert before[1:4]==[old_label,'RUNNING','0:0'] and before[5:7]==[node,'cpu=8,gres/dcu=8,mem=16G,node=1']
 assert owners()=={old:old_label} and not (folder/'terminal.json').exists()
 for index,pci in enumerate(o['pci']):
  a=json.loads(read(folder/f'card-{index}.json'))
  assert a['pci']==pci and a['synthetic'] is True and a['active'] is True and a['dtype']=='BF16'
  assert a['calls']>0 and -1<=time.time()-a['epoch']<=25
 write(w/'standby-signal-intent.json', dict(request=scope,holder=old,accounting=before))
 signal=subprocess.run(['scancel','--signal=TERM',old],capture_output=True,timeout=8)
 write(w/'standby-signal-result.json',dict(request=scope,rc=signal.returncode,stderr_SHA256=pin(signal.stderr)))
 assert signal.returncode==0
 deadline=time.monotonic()+80
 while time.monotonic()<deadline:
  [row]=account(old)
  active=owners()
  assert set(active)<={old}
  if not active and row[2:4]==['COMPLETED','0:0'] and row[8] not in ('','Unknown') and (folder/'terminal.json').is_file():
   term=json.loads(read(folder/'terminal.json'))
   assert term['node']==node and term['step']==old and term['state']=='WORKER_RETURNED'
   return row
  time.sleep(1)
 raise ValueError('EXACT_STANDBY_RELEASE_NOT_CONFIRMED')
source=res/'training80-n03-reclaim-bridge-a5362d962be24077a8a025544464e409/collect_training80_dispatch_snapshot.py'
read(source,'3e1b069f93219a165cc19431a54b47bc6044cf54c557e941f5bde797f3404078')
probe_code='''import os,sys,json,socket,re,runpy
from pathlib import Path
src,node,parent,req=sys.argv[1:]
step=os.environ.get("SLURM_STEP_ID","")
assert socket.gethostname().split(".")[0]==node and os.environ.get("SLURM_JOB_ID")==parent and step.isdecimal()
assert all(os.environ.get(n)=="-1" for n in ("CUDA_VISIBLE_DEVICES","HIP_VISIBLE_DEVICES","ROCR_VISIBLE_DEVICES"))
assert os.environ.get("SLURM_STEP_GPUS") in (None,"","0","(null)")
sys.path.insert(0,str(Path(src).parent))
d=runpy.run_path(src)["device_status"]([43843,43844])
assert len(set(d["PCIs"]))==8 and d["kfd_process_count"]==d["own_device_fd_process_count"]==0 and d["occupied_requested_ports"]==[]
print(json.dumps(dict(request=req,node=node,step=parent+"."+step,boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),pci=sorted(d["PCIs"]),kfd_holder_count=d["kfd_process_count"],full_fd_inventory_performed=True,own_device_fd_count=d["own_device_fd_process_count"]),sort_keys=True))
'''
def prepost(tag):
 sub_label=label+'-'+tag
 cmd=['srun','--exact','--immediate=5','--jobid='+parent,'--nodelist='+node,'--nodes=1','--ntasks=1','--cpus-per-task=1','--mem=1024M','--gres=none','--time=00:01:00','--job-name='+sub_label,
 '/usr/bin/env','CUDA_VISIBLE_DEVICES=-1','HIP_VISIBLE_DEVICES=-1','ROCR_VISIBLE_DEVICES=-1',host,'-B','-c',probe_code,str(source),node,parent,scope]
 x=subprocess.run(cmd,capture_output=True,check=True,timeout=17)
 v=json.loads(x.stdout); assert v['request']==scope and v['node']==node and v['pci']==pcis
 until=time.monotonic()+8
 while time.monotonic()<until:
  rows=account(v['step'])
  if len(rows)==1 and rows[0][2] in ('COMPLETED','FAILED','TIMEOUT'):break
  time.sleep(.3)
 assert rows[0][1:4]==[sub_label,'COMPLETED','0:0'] and rows[0][5:7]==[node,'cpu=1,mem=1G,node=1']
 return v,rows[0]
def refill_after_clean(step, evidence_sha):
 ctl=res/'training80-n03-reclaim-bridge-a5362d962be24077a8a025544464e409'
 standby={'__name__':'current_exact_standby_core'}
 exec(compile(read(ctl/'standby_controller.py','be504e7670b40d77e503c60c93d76bf2a75003768d764d54884c5f8272976bba'),'standby_controller.py','exec'),standby)
 new=pin((scope+':bf16-refill').encode())[:32]
 f=res/('training80-dcu-standby-'+new)
 f.mkdir(mode=0o700)
 with (f/'worker.py').open('xb') as out:
  out.write(read(ctl/'standby_worker.py','dc8820e17b8d4d2886325c6093ad8884e6a5a1085e0eedd40eb53cfb12235059'));out.flush();os.fsync(out.fileno())
 write(f/'intent.json',dict(request=new,publication=precert['publication'],node=node,synthetic=True,previous_terminal=step,physical_SHA256=evidence_sha))
 start=standby['spawn'](f,node,{'parent':parent,'pci':pcis},10500,new)
 standby['write'](f,'submission-receipt.json',dict(request=new,synthetic=True,submit_records=[start]))
 return {"scope": new, "submission": start}

def recover_before_gpu():
 if any(os.path.lexists(w/n) for n in ('GPU_INTENT.json','root-gpu-launch-intent.json','root-controller-result.json')):
  return None
 if not (w/'standby-signal-result.json').is_file():
  return None
 signal=json.loads(read(w/'standby-signal-result.json'))
 if signal['request']!=scope or signal['rc']!=0:
  return None
 with (res/'.training80-dcu-standby.lock').open('ab') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  [row]=account(old)
  if row[2:4]!=['COMPLETED','0:0'] or row[8] in ('','Unknown') or owners() or account(by_label=label):
   return None
  returned=json.loads(read(folder/'terminal.json'))
  assert (returned['node'],returned['step'],returned['state'])==(node,old,'WORKER_RETURNED')
  checked,snapshot_row=prepost('fallback')
  prior=w/'independent-preflight.json'
  if prior.is_file():
   assert checked['boot_id']==json.loads(read(prior))['boot_id']
  proof=write(w/'standby-fallback-preflight.json',checked)
  assert owners()=={} and not account(by_label=label)
  return dict(physical=snapshot_row, **refill_after_clean(old,proof))

def main():
 assert not any(os.path.lexists(w/n) for n in ('standby-signal-intent.json','GPU_INTENT.json','root-gpu-launch-intent.json','root-controller-result.json','root-failure.json'))
 with (res/'.training80-dcu-standby.lock').open('ab') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  assert not account(by_label=label)
  oldrow=release_holder()
  assert owners()=={}
  pre,pre_row=prepost('pre')
  sha=write(w/'independent-preflight.json',pre)
  assert owners()=={}
  epoch=time.time()
  intent=dict(request=scope,label=label,manifest_SHA256=precert['manifest_SHA256'],root_GPU_GO=True,
              resources=dict(CPU=8,memory_MiB=64000,DCU=1),issued_epoch=epoch,preflight_SHA256=sha)
  intent_sha=write(w/'GPU_INTENT.json',intent)
  write(w/'root-gpu-launch-intent.json',dict(request=REQUEST,scope=scope,pre=pre_row,predecessor=oldrow,epoch=epoch))
  argv=['srun','--exact','--immediate=5','--jobid='+parent,'--nodelist='+node,'--nodes=1','--ntasks=1','--cpus-per-task=8','--mem=64000M','--gres=dcu:1','--time=00:08:00','--kill-on-bad-exit=1','--job-name='+label,host,'-B',str(w/'observer/observe.py'),'--request',scope,'--intent-sha',intent_sha]
  with (w/'original-single-dcu.stdout.private').open('xb') as out,(w/'original-single-dcu.stderr.private').open('xb') as err:
   proc=subprocess.Popen(argv,stdin=subprocess.DEVNULL,stdout=out,stderr=err,start_new_session=True)
  stop=time.monotonic()+12
  handle=None
  while time.monotonic()<stop:
   rows=account(by_label=label)
   if len(rows)==1:
    handle=rows[0][0];break
   if proc.poll() is not None:break
   time.sleep(.35)
  write(w/'root-controller-visibility.json',dict(request=scope,worker_step=handle,owner_PID=proc.pid))
 rc=proc.wait(timeout=490)
 stop=time.monotonic()+12
 while time.monotonic()<stop:
  rows=account(by_label=label)
  if len(rows)==1 and rows[0][2] in ('COMPLETED','FAILED','TIMEOUT','OUT_OF_MEMORY','CANCELLED','NODE_FAIL') and rows[0][8] not in ('','Unknown'):break
  time.sleep(.4)
 assert len(rows)==1 and rows[0][2] in ('COMPLETED','FAILED','TIMEOUT','OUT_OF_MEMORY','CANCELLED','NODE_FAIL') and rows[0][8] not in ('','Unknown')
 row=rows[0]
 assert re.fullmatch(parent+r'\.\d+',row[0]) and row[5]==node and 'gres/dcu=1' in row[6].split(',')
 summary=dict(request=REQUEST,scope=scope,original=oldrow,gpu_accounting=row,rc=0,srun_rc=rc,same_boot_post=False,actual_GPU_count=1)
 with (res/'.training80-dcu-standby.lock').open('ab') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  assert owners()=={}
  post,post_row=prepost('post')
  assert post['boot_id']==pre['boot_id'] and post['pci']==pre['pci']
  post['worker_step']=row[0]
  post_pin=write(w/'independent-post.json',post)
  summary.update(post_accounting=post_row,same_boot_post=True,post_SHA256=post_pin)
  refill=refill_after_clean(row[0],post_pin)
  summary.update(standby_refill_scope=refill['scope'],standby_submission=refill['submission'])
 verifier=subprocess.run([host,'-B',str(w/'src/compute.py'),'read-terminal','--request',scope,'--manifest',precert['manifest_SHA256'],'--post-sha',post_pin],capture_output=True,timeout=15)
 summary['reader_rc']=verifier.returncode
 if verifier.returncode==0:summary['independent']=json.loads(verifier.stdout)
 else:summary['reader_stderr_SHA256']=pin(verifier.stderr)
 for n in ('observer-failure.json','observer-result.json','result.json'):
  p=w/n
  if p.is_file():
   data=read(p);v=json.loads(data)
   summary.setdefault('result_files',{})[n]=dict(SHA256=pin(data),fields={k:v[k] for k in ('passed','phase','type','code','child_rc','grant_visible') if k in v})
 summary['scheduler_observations']=scheduler_trace
 write(w/'root-controller-result.json',summary)
 print(json.dumps(summary,sort_keys=True))
try:
 main()
except Exception as error:
 import traceback
 location=[(frame.name,frame.lineno) for frame in traceback.extract_tb(error.__traceback__)][-5:]
 data=dict(request=REQUEST,scope=scope,rc=9,error=type(error).__name__,frames=location,
           stage_files={n: (w/n).exists() for n in ('standby-signal-intent.json','GPU_INTENT.json','root-gpu-launch-intent.json','root-controller-result.json')})
 try:
  data['standby_fallback']=recover_before_gpu()
 except Exception as recovery:
  data['standby_fallback_error']=type(recovery).__name__
 data['scheduler_observations']=scheduler_trace
 write(w/'root-failure.json',data)
 print(json.dumps(data,sort_keys=True))

"""Invoke the frozen step-21 body only inside the qualified untraced owner."""
from hashlib import sha256
from pathlib import Path
import runpy
import sys

from contract import FRAMEWORK, LABEL, RUN, need
from pair import BACKEND_SHA, CP20, CP20_PIN, PROVIDER_SHA, pinned
import pair
import pair_derive


def run(cli_argv, context):
    run=Path(RUN)
    fw=Path(FRAMEWORK)
    cli=fw/"tools/hygon_training_recipe.py"
    root=fw/"generation/src"
    backend=root/"gencuda/backends/hunyuanvideo_training_walltime.py"
    provider=root/"gencuda/hunyuanvideo_resume_checkpoint.py"
    need(cli_argv[:2]==[str(cli),"T09.sft"] and "--run" in cli_argv and
         all(cli_argv.count(flag)==1 and cli_argv[cli_argv.index(flag)+1]==expected for flag,expected in (
             ("--resume-from-checkpoint",str(CP20)),("--output-root",str(run/"outputs")),("--run-name",LABEL))),
         "EXACT_794_CP20_AND_NEW_NATIVE_PAIR_ARGUMENTS")
    pinned(CP20,CP20_PIN[0],CP20_PIN)
    original=pinned(backend,64<<10)[0]
    need(sha256(pinned(provider,128<<10)[0]).hexdigest()==PROVIDER_SHA and
         sha256(pinned(cli,32<<10)[0]).hexdigest()==pair_derive.CLI_SHA,"EXACT_BOUND_PAIR_NATIVE_PROVIDERS")
    body=pair_derive.derive(original)
    implementation={name:sha256(pinned(run/"src"/name,64<<10)[0]).hexdigest() for name in ("pair.py","pair_derive.py")}
    implementation.update(original_backend=BACKEND_SHA,instrumented_body=sha256(body).hexdigest(),
                          original_830=pair_derive.ARCHIVE_830,distinct_1401=pair_derive.ARCHIVE_1401,
                          request=context["request"],actual_gpu_step=context["step"])
    sys.path.insert(0,str(root))
    from gencuda.backends import hunyuanvideo_training_walltime as native
    need(Path(native.__file__)==backend and Path(native.resume_checkpoint.__file__)==provider,
         "EXACT_ACTUAL_ONE_CARD_PAIRED_NATIVE_IMPORT")
    namespace=vars(native).copy()
    namespace.update(_pair=pair,_pair_implementation=implementation)
    exec(compile(body,str(run/"src/derived_step21_body.py"),"exec"),namespace)
    previous=native.run_hunyuanvideo_training
    native.run_hunyuanvideo_training=namespace["run_hunyuanvideo_training"]
    try:
        sys.argv=list(cli_argv)
        sys.path.insert(0,str(cli.parent))
        runpy.run_path(str(cli),run_name="__main__")
    finally:
        native.run_hunyuanvideo_training=previous

"""Apply the short native continuation to the reviewed first-update transformations."""
from original_delta import backend_delta as original_backend
from original_delta import trainer_delta as original_trainer


def change(source, old, new):
    if source.count(old) != 1:
        raise ValueError("frozen ratchet anchor differs: " + old[:65])
    return source.replace(old, new, 1)


def trainer_delta(original):
    source = original_trainer(original).decode()
    for old, new in (
        ('            path = os.path.basename(args.resume_from_checkpoint)',
         '            path = args.resume_from_checkpoint'),
        ('                if args.genmlu_external_resume_from_checkpoint\n                else os.path.join(args.output_dir, path)',
         '                if args.genmlu_external_resume_from_checkpoint or os.path.isabs(path)\n'
         '                else os.path.join(args.output_dir, path)'),
        ('                global_step = int(os.path.basename(path).split("-")[1])\n',
         '                global_step = int(os.path.basename(path).split("-")[1])\n'
         '                witness.after_resume(unet, optimizer, lr_scheduler, global_step)\n'),
        ('                witness.after_step(optimizer, accelerator)\n                lr_scheduler.step()\n',
         '                witness.after_step(optimizer, accelerator)\n                lr_scheduler.step()\n'
         '                witness.after_schedule(lr_scheduler)\n'),
        ('            if global_step == 1:\n                break\n\n        if global_step == 1:',
         '            if global_step == 3:\n                break\n\n        if global_step == 3:'),
    ):
        source = change(source, old, new)
    compile(source, "native-ratchet-trainer", "exec")
    return source.encode()


def backend_delta(original):
    source = original_backend(original)
    for old, new in (
        ('    expected = 1\n', '    expected = 2\n'),
        ('list(range(1, 2))', 'list(range(2, 4))'),
        ('"steps": 1,', '"steps": 2,'),
        ('command.extend(["--gencuda_external_resume_from_checkpoint", str(resume_checkpoint)])',
         'command.extend(["--resume_from_checkpoint", str(resume_checkpoint)])'),
    ):
        source = change(source, old, new)
    compile(source, "native-ratchet-backend", "exec")
    return source

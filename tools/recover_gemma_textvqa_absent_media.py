"""Recover the two absent answerless TextVQA batches over bounded binary SSH."""

import argparse
import json
from pathlib import Path
import re
import shlex
import struct
import subprocess
from threading import Timer
from uuid import uuid4

import stage_gemma_textvqa_val5000_media as media
from stream_internvl_public_segment import REMOTE_COMMAND


REPO = Path(__file__).resolve().parents[1]
LOCAL = REPO / 'local-only'
ORIGINAL = LOCAL / 'gemma-textvqa-val5000-target-transfer-v1'
MANIFEST = LOCAL / 'gemma-textvqa-val5000-complete-reread-v1/asset-manifest.private.json'
STATUS = 'status-e346a47343864eca8f377464e329b1ca.transport.json'
STATUS_SHA = '820aeaace9a74f1dab39b9aa8f27bb142355a6637ffc2c9414c9eb3c7f46eb3b'
ORIGINALS = {
    21: ('batch-021-retry1.transport.json', 'd5eeb15984d8451bbdd2a7592dc85dda',
         '18a112afd8bfff83b05a1a3dc93294b7a0f0406c0289112c71d0bf95cd389e96'),
    22: ('batch-022.transport.json', '748139e57a5b425499e4a3a9256f1734',
         '6176f946e197675a8bf5c94c731346ef77e28b57751bec81a9f69f5218b97f01'),
}
BOOT = r'''
import json, os, signal
from pathlib import Path

def expired(*_):
    raise TimeoutError("answerless media receiver deadline")

signal.signal(signal.SIGALRM, expired)
signal.setitimer(signal.ITIMER_REAL, 200)
destination=Path('/public/home/aclsylqidf/hygon-inference-refactor-20261014/incoming')/('gemma-textvqa-val5000-media-'+MANIFEST[:16])
basename=f'batch-{INDEX:03d}'
if not (os.getuid()==154459 and destination.resolve(strict=True)==destination
        and destination.stat().st_uid==os.getuid()
        and not any(os.path.lexists(destination/name) for name in (basename,basename+'.incomplete'))):
    raise ValueError("authority or empty original batch namespace differs")
print(json.dumps(dict(event="READY",request=REQUEST,index=INDEX,roster_SHA256=ROSTER),sort_keys=True),flush=True)
'''


def object_at(path, digest):
    raw = path.read_bytes()
    media.need(media.digest(raw) == digest, 'original receipt bytes differ')
    return json.loads(raw)


def prepare(index):
    media.need(media.digest(Path(media.__file__).read_bytes()) ==
               '2b85c9399fc7a8ff47dd84b41f47e20d76ee4f0b23bf11926e3906d364266bc3',
               'original media receiver bytes differ')
    filename, prior_request, digest = ORIGINALS[index]
    prior = object_at(ORIGINAL / filename, digest)
    media.need(prior['request'] == prior_request and prior['remote_outcome'] == 'UNKNOWN'
               and prior['payload_flushed'] is False and prior['remote_received'] is False,
               'original execution boundary differs')
    obs = object_at(ORIGINAL / STATUS, STATUS_SHA)
    seen = obs['response']
    media.need(obs['remote_outcome'] == 'RESPONSE_OBSERVED' and obs['authority_verified'] and seen['rc'] == 0
               and seen['manifest_SHA256'] == media.MANIFEST_SHA and seen['absent'] == [21, 22]
               and not seen['incomplete'] and not seen['failed_verification'], 'authoritative original absence differs')
    roster = media.batches(media.load_manifest(MANIFEST))[index]
    payload, roster_sha = media.packet(index, roster, LOCAL.resolve(strict=True))
    expected = json.loads(media.frozen_plan(ORIGINAL))[index]
    media.need(roster_sha == expected['roster_SHA256'] and len(payload) <= 13 << 20
               and len(roster) == expected['images'], 'immutable media plan differs')
    return payload, expected


def recover(index, publication):
    payload, expected = prepare(index)
    request = uuid4().hex
    journal = LOCAL / f'gemma-textvqa-recovery-{index:03d}-{request}'
    journal.mkdir()
    roster = expected['roster_SHA256']
    context = dict(MANIFEST=media.MANIFEST_SHA, ROSTER=roster, REQUEST=request, INDEX=index)
    program = ('\n'.join(f'{key}={value!r}' for key, value in context.items()) + '\n' + BOOT + media.REMOTE).encode()
    media.need(len(program) <= 32768, 'published receiver exceeds the existing bootstrap envelope')
    media.save(journal / 'intent.json', media.document(dict(
        request=request, publication=publication, index=index, original_request=ORIGINALS[index][1],
        prior_absence_SHA256=STATUS_SHA, roster_SHA256=roster, payload_bytes=len(payload))))

    with subprocess.Popen([*media.transport(), shlex.join(REMOTE_COMMAND)], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as ssh:
        def stop():
            if ssh.poll() is None:
                ssh.kill()

        def read():
            raw = ssh.stdout.readline(8193)
            media.need(0 < len(raw) <= 8192, 'missing original target response')
            return json.loads(raw)

        timer = Timer(210, stop)
        timer.daemon = True
        timer.start()
        try:
            ssh.stdin.write(struct.pack('<Q', len(program)) + program)
            ssh.stdin.flush()
            ready = read()
            media.need(ready == dict(event='READY', request=request, index=index, roster_SHA256=roster),
                       'target did not confirm an empty original batch')
            media.save(journal / 'ready.json', media.document(ready))
            media.save(journal / 'payload-intent.json', media.document(dict(bytes=len(payload), SHA256=media.digest(payload))))
            media.need(ssh.stdin.write(payload) == len(payload), 'short media upload')
            ssh.stdin.close()
            receipt = read()
            media.need(receipt == dict(rc=0, request=request, index=index, manifest_SHA256=media.MANIFEST_SHA,
                                      roster_SHA256=roster, verified_target_images=expected['images'],
                                      verified_target_bytes=expected['media_bytes'], answer_rows_transferred=0),
                       'target readback or published batch receipt differs')
            media.save(journal / 'receipt.json', media.document(receipt))
            media.need(ssh.wait(timeout=5) == 0, 'target process exit differs')
            print(json.dumps(receipt, sort_keys=True), flush=True)
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            attempted = (journal / 'payload-intent.json').is_file()
            media.save(journal / 'unresolved.json', media.document(dict(request=request, index=index,
                       payload_attempt_intent_exists=attempted, error_type=type(error).__name__)))
            stop()
            raise RuntimeError(f'{request} needs target readback before any further attempt') from None
        finally:
            timer.cancel()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('index', type=int, choices=tuple(ORIGINALS))
    parser.add_argument('--publication', required=True)
    args = parser.parse_args()
    if not re.fullmatch('[0-9a-f]{40}', args.publication):
        parser.error('expected the exact source publication')
    recover(args.index, args.publication)

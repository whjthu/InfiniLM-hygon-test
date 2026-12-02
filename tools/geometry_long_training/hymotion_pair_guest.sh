#!/bin/bash
# Run inside a newly authorized numbered 1-DCU Slurm step on the already qualified n17 node.
set -euo pipefail
umask 077

if [[ $# != 3 ]]; then
    echo 'Usage: hymotion_pair_guest.sh <reviewed-source-dir> <private-output-dir> <fresh-node-local-scratch>' >&2
    exit 2
fi

readonly root=/public/home/aclsylqidf/hygon-inference-refactor-20261014
readonly oldcode="$root/incoming/hymotion-b10-cp1to2-v2-n17-a450b3ac112042bcb59561f8aeb2dd92-source"
readonly original="$root/results/hymotion-b10-cp1to2-v2-n17-dc4f6ac377bb4fa980fa45815ddca369/durable/train"
readonly pipes="$root/results/hymotion-b10-pipe-cpu-aec09f48fe37-aec09f48fe3749df858bef73518f84ea"
readonly framework="$root/results/training-hymotion-target-meta-CPU-v2/source"
readonly data="$root/results/hymotion-dual-cache-native-307a9a4ecb01/evidence/train-cache"
readonly weights="$root/candidates/training-hymotion-official-base-v1"
readonly qwen=/public/home/aclsylqidf/shared/.infinifabric-models-20261027-fef304a05440/Qwen3-8B--b968826d9c46dd6066d109eabc6255188de91218
readonly clip="$root/candidates/training-hymotion-clip-text-only-32bd642-v1"
readonly runtime="$root/results/training-t06-sdxl-runtime-v1"
readonly apptainer=/public/software/apps/apptainer/1.3.4/bin/apptainer

[[ ${SLURM_JOB_ID:-} == 1103606 && ${SLURM_STEP_ID:-x} =~ ^[0-9]+$ && ${SLURM_STEP_ID:-} != 6352 ]]
[[ $(hostname -s) == f13r1n17 && ${SLURM_GPUS_ON_NODE:-} == 1 && ${SLURM_STEP_GPUS:-x} =~ ^[0-9]+$ ]]
[[ $1 == /* && $2 == "$root"/results/* && $3 == /tmp/* && -d $1 && -d $2 && -d $3 && ! -e $2/train ]]

exec "$apptainer" exec --rocm --contain --no-mount home,cwd --pwd / \
    --bind "$1:/paired-new:ro" --bind "$2:/output:rw" --bind "$3:/tmp:rw" \
    --bind "$oldcode:/owner-code:ro" --bind "$original:/original:ro" \
    --bind "$pipes/bundle:/bundle:ro" --bind "$pipes/upstream:/hymotion-src:ro" \
    --bind "$pipes/python-dependencies:/project-dependencies:ro" \
    --bind "$framework:/qualified:ro" --bind "$data:/data:ro" \
    --bind "$weights:/weights:ro" --bind "$qwen:/qwen:ro" --bind "$clip:/clip:ro" \
    --bind "$runtime:/training-runtime:ro" --bind /usr/local/hyhal:/opt/hyhal:ro \
    "$root/containers/dtk26-sandbox-r1" /bin/bash --noprofile --norc -c '
set -euo pipefail
umask 077
ulimit -c 0
source /opt/dtk/env.sh >&2
unset PYTHONPYCACHEPREFIX MIOPEN_SYSTEM_DB_PATH MIOPEN_LOCKFILE_DIR MIOPEN_LOCKFILE_PATH
export HOME=/tmp XDG_CACHE_HOME=/tmp/.cache XDG_CONFIG_HOME=/tmp/.config TMPDIR=/tmp HF_HOME=/tmp/hf
export PYTHONPATH=/project-dependencies:/training-runtime/site PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODELSCOPE_OFFLINE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
exec /usr/bin/python3 -B -u /paired-new/hymotion_pair.py pair \
    --pair-code /owner-code --original /original --framework /qualified/framework/generation/src \
    --source /hymotion-src --weights /weights --qwen /qwen --clip /clip \
    --input-manifest /data/training-data-manifest.json --output /output/train
'

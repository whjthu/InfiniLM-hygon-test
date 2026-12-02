#!/bin/bash
set -euo pipefail
umask 077

[[ $# == 4 ]]
readonly node="$1" stage="$2" output="$3" pair_sha="$4"
readonly root=/public/home/aclsylqidf/hygon-inference-refactor-20261014
readonly data="$root/datasets/domain-public-v1"
readonly pair="$root/results/hymotion-b10-checkpoint-rate-pair-3919aae65cb0/train"
readonly encoder="$root/results/hymotion-dual-cache-native-307a9a4ecb01/source"
readonly pipes="$root/results/hymotion-b10-pipe-cpu-aec09f48fe37-aec09f48fe3749df858bef73518f84ea"
readonly framework="$root/results/training-hymotion-target-meta-CPU-v2/source"
readonly geometry="$root/results/hymotion-wooden-native-cpu-fefb78971780/source/assets"
readonly base="$root/candidates/training-hymotion-official-base-v1"
readonly qwen=/public/home/aclsylqidf/shared/.infinifabric-models-20261027-fef304a05440/Qwen3-8B--b968826d9c46dd6066d109eabc6255188de91218
readonly clip="$root/candidates/training-hymotion-clip-text-only-32bd642-v1"
readonly runtime="$root/results/training-t06-sdxl-runtime-v1"
readonly apptainer=/public/software/apps/apptainer/1.3.4/bin/apptainer

[[ ${SLURM_JOB_ID:-} == 1103606 && ${SLURM_STEP_ID:-} =~ ^[0-9]+$ && $(hostname -s) == "$node" ]]
[[ ${SLURM_GPUS_ON_NODE:-} == 1 && ${SLURM_STEP_GPUS:-} =~ ^[0-9]+$ ]]
grep -Eq "/job_1103606(\.scope)?/step_${SLURM_STEP_ID}(\.scope)?(/|$)" /proc/self/cgroup
[[ "$stage" == "$root"/incoming/* && "$output" == "$root"/results/* && -d "$stage" && -d "$output" ]]
[[ "$pair_sha" =~ ^[0-9a-f]{64}$ && ! -e "$output/evaluation" ]]
cache="$output/runtime"
case "$(findmnt -n -o FSTYPE --target "$output")" in
    nfs|nfs4|afs|openafs) ;;
    *) echo "HY-Motion LLVM temporary files and caches require shared storage" >&2; exit 2 ;;
esac
mkdir -m 700 "$cache" "$cache/tmp"
scratch=$(mktemp -d /tmp/hymotion-b11.XXXXXXXX)
cleanup() {
    local reference="$scratch/reference" cohort="$scratch/reference/cohort-calibration-walking-c3d"
    rm -f -- "$cohort/Male2Walking_c3d.zip" "$cohort/calibration-B10-B11-original-first.json" \
      "$reference/Male2_bvh.zip" "$reference/locomotion-selected-85.private.json" "$reference/wooden-publisher-76957e3"
    rmdir -- "$cohort" "$reference" "$scratch" 2>/dev/null || true
}
trap cleanup EXIT

"$apptainer" exec --rocm --contain --no-mount home,cwd --pwd /hymotion-src \
  --bind "$stage:/new:ro" --bind "$output:/output:rw" --bind "$scratch:/scratch:rw" \
  --bind "$cache:/runtime-writable:rw" --bind "$cache/tmp:/tmp:rw" \
  --bind "$pair:/pair:ro" --bind "$encoder:/native-text:ro" \
  --bind "$pipes/bundle:/bundle:ro" --bind "$pipes/upstream:/hymotion-src:ro" \
  --bind "$pipes/python-dependencies:/project-dependencies:ro" --bind "$framework:/qualified:ro" \
  --bind "$base:/weights:ro" --bind "$qwen:/input-qwen:ro" --bind "$clip:/input-clip:ro" \
  --bind "$data:/public-data:ro" --bind "$geometry:/geometry:ro" \
  --bind "$runtime:/training-runtime:ro" --bind /usr/local/hyhal:/opt/hyhal:ro \
  "$root/containers/dtk26-sandbox-r1" /bin/bash --noprofile --norc -c '
    set -euo pipefail
    umask 077
    ulimit -c 0
    source /opt/dtk/env.sh >&2
    unset PYTHONPYCACHEPREFIX MIOPEN_SYSTEM_DB_PATH MIOPEN_LOCKFILE_DIR MIOPEN_LOCKFILE_PATH
    export HOME=/runtime-writable XDG_CACHE_HOME=/runtime-writable/xdg-cache
    export XDG_CONFIG_HOME=/runtime-writable/xdg-config TMPDIR=/tmp TMP=/tmp TEMP=/tmp HF_HOME=/runtime-writable/hf
    export MIOPEN_USER_DB_PATH=/runtime-writable/miopen-db MIOPEN_CUSTOM_CACHE_DIR=/runtime-writable/miopen-kernels
    export TRITON_CACHE_DIR=/runtime-writable/triton TORCHINDUCTOR_CACHE_DIR=/runtime-writable/torchinductor
    export CUDA_CACHE_PATH=/runtime-writable/cuda-cache
    mkdir -p "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$HF_HOME" "$MIOPEN_USER_DB_PATH" "$MIOPEN_CUSTOM_CACHE_DIR" \
      "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$CUDA_CACHE_PATH"
    df -PT /tmp /runtime-writable | cut -d " " -f2- > /output/runtime-filesystem.txt
    export PYTHONPATH=/hymotion-src:/qualified/framework/generation/src:/project-dependencies:/training-runtime/site:/bundle:/new/scorer
    export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODELSCOPE_OFFLINE=1
    export HY_MOTION_QWEN_PATH=/input-qwen HY_MOTION_CLIP_PATH=/input-clip OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

    reference=/scratch/reference
    mkdir -p "$reference/cohort-calibration-walking-c3d"
    ln -s /public-data/accad-male2-bvh/Male2_bvh.zip "$reference/Male2_bvh.zip"
    ln -s /public-data/accad-male2-walking-c3d/Male2Walking_c3d.zip "$reference/cohort-calibration-walking-c3d/Male2Walking_c3d.zip"
    ln -s /new/reference/calibration-B10-B11-original-first.json "$reference/cohort-calibration-walking-c3d/calibration-B10-B11-original-first.json"
    ln -s /new/reference/locomotion-selected-85.private.json "$reference/locomotion-selected-85.private.json"
    ln -s /geometry "$reference/wooden-publisher-76957e3"
    exec /usr/bin/python3 -B -u /new/hymotion_b11_eval.py \
        --pair /pair --pair-sha "$1" --weights /weights --source /hymotion-src \
        --original-text /native-text/inside.py --reference "$reference" --output /output/evaluation
  ' bash "$pair_sha"

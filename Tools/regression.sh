#!/bin/zsh
# Direct3D-V3 regression suite (P5, AB-T-0756): golden replays of CUDA oracle runs, gated on mesh agreement.
#
#   Tools/regression.sh [quick|full1024|full] [--weights <Direct3D-V3 snapshot>] [--goldens <oracle evidence dir>]
#                       [--images <DEV/Direct3DV3Oracle/out>] [--max-gb 40]
#
# A replay feeds the Swift port the oracle's own noise draws and stage inputs, so it follows the same trajectory up
# to numerics. Single CUDA runs differ between seeds far more than a replay does (AB-R-1276: F 0.899-0.971 at
# tau 0.005 across CUDA seeds, against 0.9999-1.0000 for a replay), so a replay is the only per-checkpoint gate.
#
# What it covers: code changes against the released checkpoint (Direct3D-V3-1.1 @ 3df0baaf). For a FINE-TUNED
# checkpoint the goldens must come from that checkpoint: rerun the oracle job with D3D_WEIGHTS_REPO / D3D_WEIGHTS_REV
# (DEV/Direct3DV3Oracle/job/d3d_job.py), pull the goldens, convert them (goldens_to_safetensors.py), then run this
# script with --weights and --goldens pointing at the new files.
#
# Gates, from the replay scores measured on the released checkpoint in bf16 (AB-R-1274, AB-R-1275, AB-R-1276):
#   forward step 0 worst cos >= 0.9995       measured 0.99985-0.99989
#   mesh F at one voxel        >= 0.99         measured 0.9936-0.9989 (s512), 0.9964-0.9980 (s1024, s1536)
#   mesh F at tau 0.005        >= 0.995        measured 0.9988-1.0000
# Cases (garments first, AB-D-0322):
#   dress   G_dress_1024           example dress, 512 -> 1024         quick + full   (~5 min)
#   shoes   G_trellis2_shoes_1024  TRELLIS.2 coarse shoe, 512 -> 1024  full           (~5 min)
#   ex6     G_ex6_1024             upstream example 6, 512 -> 1024     full           (~5 min)
#   d1536   G_trellis2_dress_1536  TRELLIS.2 dress, 1536 stage only    full           (~34 min, ~31 GB)
# full1024 is full without the 1536 stage (for a checkpoint that only changes the 1024 denoiser).
# The skirt, top and hair have no noise goldens: they are covered by CUDA seed-variance bands only (AB-R-1275).

set -u
here=${0:A:h}
pkg=${here:h}
tier=${1:-quick}; [[ $# -gt 0 ]] && shift
weights=/Volumes/DEV_VOL1/Models/models--wushuang98--Direct3D-V3-1.1/snapshots/3df0baaf29128ec512e878e4d630489aec72a85d
goldens=/Volumes/DEV_VOL1/Evidence/direct3dv3-oracle-2026-12-12
images=/Volumes/Satechi/Development/mlxengine-3d/DEV/Direct3DV3Oracle/out
maxgb=40
while [[ $# -gt 0 ]]; do
  case $1 in
    --weights) weights=$2; shift 2;;
    --goldens) goldens=$2; shift 2;;
    --images) images=$2; shift 2;;
    --max-gb) maxgb=$2; shift 2;;
    *) echo "unknown argument $1"; exit 2;;
  esac
done
gate=$pkg/.build/release/d3d-gate
[[ -x $gate ]] || { echo "build first: swift build -c release --product d3d-gate"; exit 2; }
out=${TMPDIR:-/tmp}/d3d-regression-$$; mkdir -p $out
failures=0

check() {   # check <label> <log> <min F one voxel> <min F tau 0.005>
  local label=$1 log=$2 f1=$3 f5=$4 ok=1
  local voxel=$(grep -E "mesh tau 0\.00(1|2)|mesh tau 0\.0007" $log | sed -E 's/.* F ([0-9.]+).*/\1/')
  local loose=$(grep -E "mesh tau 0\.0050" $log | sed -E 's/.* F ([0-9.]+).*/\1/')
  [[ -z $voxel || -z $loose ]] && ok=0
  for f in ${(f)voxel}; do (( f >= f1 )) || ok=0; done
  for f in ${(f)loose}; do (( f >= f5 )) || ok=0; done
  echo "$([[ $ok == 1 ]] && echo PASS || echo FAIL) $label: F one voxel ${(j:, :)${(f)voxel}}; F tau 0.005 ${(j:, :)${(f)loose}}"
  [[ $ok == 1 ]] || failures=$((failures + 1))
}

forward() {   # forward <label> <golden> <stage>
  local log=$out/$1_forward.log
  $gate --mode forward --dtype bf16 --weights $weights --golden $goldens/$2/golden_st --stage $3 --max-gb $maxgb > $log 2>&1
  local cos=$(grep -E "mode forward" $log | sed -E 's/.*worst cos ([0-9.]+).*/\1/')
  if [[ -n $cos ]] && (( cos >= 0.9995 )); then echo "PASS $1 forward s$3: worst cos $cos"
  else echo "FAIL $1 forward s$3: worst cos ${cos:-none} ($log)"; failures=$((failures + 1)); fi
}

replay() {   # replay <label> <golden> <resolution> <start stage>
  local log=$out/$1_replay.log
  $gate --mode pipeline --dtype bf16 --chunk 8192 --weights $weights --image $images/$2/reference_rgba.png \
    --golden $goldens/$2/golden_st --resolution $3 --start-stage $4 --noise golden --max-gb $maxgb \
    --out $out/$1.glb > $log 2>&1
  check "$1 replay ($4 -> $3)" $log 0.99 0.995
}

echo "Direct3D-V3 regression ($tier): weights $weights"
forward dress G_dress_1024 1024
replay dress G_dress_1024 1024 512
if [[ $tier == full || $tier == full1024 ]]; then
  forward shoes G_trellis2_shoes_1024 1024
  replay shoes G_trellis2_shoes_1024 1024 512
  replay ex6 G_ex6_1024 1024 512
fi
[[ $tier == full ]] && replay d1536 G_trellis2_dress_1536 1536 1536
echo "logs: $out"
if (( failures == 0 )); then echo "REGRESSION PASSED"; else echo "REGRESSION FAILED ($failures)"; exit 1; fi

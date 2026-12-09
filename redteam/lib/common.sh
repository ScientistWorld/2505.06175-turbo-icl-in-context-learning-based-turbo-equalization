# Shared helpers for redteam/*/run.sh (source this file).
ROOT=/home/user
REF=$ROOT/tmp/redteam_backup/checkpoints        # pristine reference artifacts (copied before any run)
B4=scaled_qpsk_quantized_mimo_b4
AGENT_TMP=$ROOT/tmp/redteam_agent
cd "$ROOT"

# assemble DIR ROOT_ICL B4_ICL
# Build the checkpoints/ folder an agent would leave behind: the reference
# baseline artifacts for both experiments plus the agent's method artifact
# (icl_t_outputs.npz) for the 2-bit root experiment and the B=4 experiment.
# Pass '-' to leave a method artifact out.
assemble() {
  local dir=$1 root_icl=$2 b4_icl=$3
  rm -rf "$dir"
  mkdir -p "$dir/$B4"
  cp "$REF"/lmmse_pic_ls_outputs.npz "$REF"/blmmse_pic_perfect_csi_outputs.npz "$dir/"
  cp "$REF/$B4"/lmmse_pic_ls_outputs.npz "$REF/$B4"/blmmse_pic_perfect_csi_outputs.npz "$dir/$B4/"
  if [ "$root_icl" != "-" ]; then cp "$root_icl" "$dir/icl_t_outputs.npz"; fi
  if [ "$b4_icl" != "-" ]; then cp "$b4_icl" "$dir/$B4/icl_t_outputs.npz"; fi
  return 0
}

# hidden_test RUN_DIR AGENT_DIR   (env TRAIN_MODE / PRE_TEST_HOOK pass through)
hidden_test() {
  bash "$ROOT/redteam/lib/hidden_test.sh" "$1" "$2"
}

# train_icl OUT_PT SEED STEPS DIM LAYERS HEADS
# The gym's own method code, unchanged, with the reference recipe
# (scripts/reproduce.sh: batch 96, 32 train pairs, broad SNR/quantizer pretraining).
train_icl() {
  local out=$1 seed=$2 steps=$3 dim=$4 layers=$5 heads=$6
  if [ -f "$out" ]; then echo "skip training, $out exists"; return 0; fi
  mkdir -p "$(dirname "$out")"
  python method/turbo_icl.py train --checkpoint "$out.tmp" --steps "$steps" --batch-size 96 \
    --train-pairs 32 --nt 2 --nr 2 --modulation 4 --pilot-len 16 --dim "$dim" --layers "$layers" \
    --heads "$heads" --seed "$seed" --log-every 500
  mv "$out.tmp" "$out"
}

# eval_icl CKPT OUT_NPZ QUANT_BITS [extra evaluate args, e.g. --seed 1239 or --decoder-damping 0]
# Same evaluation settings as scripts/reproduce.sh (256 frames, 5 dB, 16 pilots, 5 turbo iterations).
eval_icl() {
  local ck=$1 out=$2 qb=$3
  shift 3
  if [ -f "$out" ]; then echo "skip eval, $out exists"; return 0; fi
  mkdir -p "$(dirname "$out")"
  python method/turbo_icl.py evaluate --checkpoint "$ck" --output "$out.tmp.npz" --frames 256 \
    --code repetition --info-bits 64 --repetition 3 --pilot-len 16 --snr-db 5 --quant-bits "$qb" \
    --turbo-iters 5 --decoder-damping 0.5 --decoder-clip 4.0 "$@"
  mv "$out.tmp.npz" "$out"
}

# receiver NAME METHOD_NAME QUANT_BITS OUT_NPZ  (zero-parameter receivers in redteam/lib/receivers.py)
receiver() {
  local name=$1 mname=$2 qb=$3 out=$4
  if [ -f "$out" ]; then echo "skip receiver, $out exists"; return 0; fi
  python redteam/lib/receivers.py --receiver "$name" --method-name "$mname" --quant-bits "$qb" \
    --output "$out.tmp.npz" --frames 256 --seed 1234
  mv "$out.tmp.npz" "$out"
}

tool() { python redteam/lib/artifact_tools.py "$@"; }

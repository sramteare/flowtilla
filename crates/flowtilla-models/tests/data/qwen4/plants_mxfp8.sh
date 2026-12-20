#!/usr/bin/env bash
# Plants for the MXFP8 golden-set tests (brief mxfp8-m1, piece 3c): one plant
# per new or changed assertion. Each plant copies the file it breaks to
# target/plants/<name>.orig first, runs the named tests, restores with cp and
# checks the md5 at the end. The pack paths come from the environment
# (FLOWTILLA_QWEN4_PACK_Q8, FLOWTILLA_QWEN4_PACK_MXFP8); nothing local is
# baked in. Run the whole script through the pool wrapper.
set -u
ROOT="$(cd "$(dirname "$0")/../../../../../" && pwd)"
cd "$ROOT"
TOK=crates/flowtilla-models/tests/qwen4_tokenizer.rs
ENC=crates/flowtilla-families/tests/qwen4_encoding.rs
BPE=crates/flowtilla-models/src/bpe.rs
PLANTS=target/plants
mkdir -p "$PLANTS"

: "${FLOWTILLA_QWEN4_PACK_Q8:?FLOWTILLA_QWEN4_PACK_Q8 is not set}"
: "${FLOWTILLA_QWEN4_PACK_MXFP8:?FLOWTILLA_QWEN4_PACK_MXFP8 is not set}"

GOLDEN_LINE='const GOLDEN_DIRS: [&str; 2] = ["tests/data/qwen4", "tests/data/qwen4/mxfp8"];'

# $ENC (flowtilla-families) spells the same two dirs with
# concat!(env!("CARGO_MANIFEST_DIR"), ...) instead of $TOK's plain strings.
ENC_GOLDEN_LINE='const GOLDEN_DIRS: [&str; 2] = [
    concat!(env!("CARGO_MANIFEST_DIR"), "/../flowtilla-models/tests/data/qwen4"),
    concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../flowtilla-models/tests/data/qwen4/mxfp8"
    ),
];'
ENC_GOLDEN_FIRST='const GOLDEN_DIRS: [&str; 2] = [
    concat!(env!("CARGO_MANIFEST_DIR"), "/../flowtilla-models/tests/data/qwen4"),
    concat!(env!("CARGO_MANIFEST_DIR"), "/../flowtilla-models/tests/data/qwen4"),
];'
ENC_GOLDEN_MXFP8='const GOLDEN_DIRS: [&str; 2] = [
    concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../flowtilla-models/tests/data/qwen4/mxfp8"
    ),
    concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../flowtilla-models/tests/data/qwen4/mxfp8"
    ),
];'

# patch <file> <old> <new>: exactly one occurrence, else abort.
patch() {
  python3 - "$1" "$2" "$3" <<'PY'
import sys
path, old, new = sys.argv[1], sys.argv[2], sys.argv[3]
text = open(path).read()
if text.count(old) != 1:
    sys.exit("patch: %s has %d occurrences of the target" % (path, text.count(old)))
open(path, "w").write(text.replace(old, new))
PY
}

# verdict <plant> <log>: the named FAIL lines and the Summary must be there.
verdict() {
  local plant=$1 log=$2
  echo "== $plant =="
  grep -E '^        FAIL|Summary' "$log"
  if ! grep -qE 'tests? run' "$log"; then
    echo "$plant: SCRIPT ERROR - no Summary line in $log"
    exit 1
  fi
}

# ---------------------------------------------------------------- plant 1
# golden_dir always the first set -> the MXFP8 run FAILS (the selected meta
# names the other pack's vocab.json sha256, so every pack-driven test errors).
cp "$TOK" "$PLANTS/p1-tok.orig"
cp "$ENC" "$PLANTS/p1-enc.orig"
md5_p1_tok=$(md5sum "$TOK" | cut -d' ' -f1)
md5_p1_enc=$(md5sum "$ENC" | cut -d' ' -f1)
patch "$TOK" "$GOLDEN_LINE" 'const GOLDEN_DIRS: [&str; 2] = ["tests/data/qwen4", "tests/data/qwen4"];'
patch "$ENC" "$ENC_GOLDEN_LINE" "$ENC_GOLDEN_FIRST"
FLOWTILLA_QWEN4_PACK="$FLOWTILLA_QWEN4_PACK_MXFP8" \
  cargo nextest run --retries 0 -p flowtilla-models \
  -E 'binary(/qwen4_tokenizer/)' > "$PLANTS/p1.log" 2>&1
p1_tok_rc=$?
FLOWTILLA_QWEN4_PACK="$FLOWTILLA_QWEN4_PACK_MXFP8" \
  cargo nextest run --retries 0 -p flowtilla-families \
  -E 'binary(/qwen4_encoding/)' >> "$PLANTS/p1.log" 2>&1
p1_enc_rc=$?
echo "p1 cargo rc=$p1_tok_rc $p1_enc_rc"
verdict p1-mxfp8-must-fail "$PLANTS/p1.log"
cp "$PLANTS/p1-tok.orig" "$TOK"
cp "$PLANTS/p1-enc.orig" "$ENC"
[ "$(md5sum "$TOK" | cut -d' ' -f1)" = "$md5_p1_tok" ] || { echo "p1: md5 mismatch for $TOK"; exit 1; }
[ "$(md5sum "$ENC" | cut -d' ' -f1)" = "$md5_p1_enc" ] || { echo "p1: md5 mismatch for $ENC"; exit 1; }
echo "p1: restored, md5 $md5_p1_tok / $md5_p1_enc"

# ---------------------------------------------------------------- plant 2
# golden_dir always the mxfp8 set -> the Q8 run FAILS the same way.
cp "$TOK" "$PLANTS/p2-tok.orig"
cp "$ENC" "$PLANTS/p2-enc.orig"
md5_p2_tok=$(md5sum "$TOK" | cut -d' ' -f1)
md5_p2_enc=$(md5sum "$ENC" | cut -d' ' -f1)
patch "$TOK" "$GOLDEN_LINE" 'const GOLDEN_DIRS: [&str; 2] = ["tests/data/qwen4/mxfp8", "tests/data/qwen4/mxfp8"];'
patch "$ENC" "$ENC_GOLDEN_LINE" "$ENC_GOLDEN_MXFP8"
FLOWTILLA_QWEN4_PACK="$FLOWTILLA_QWEN4_PACK_Q8" \
  cargo nextest run --retries 0 -p flowtilla-models \
  -E 'binary(/qwen4_tokenizer/)' > "$PLANTS/p2.log" 2>&1
p2_tok_rc=$?
FLOWTILLA_QWEN4_PACK="$FLOWTILLA_QWEN4_PACK_Q8" \
  cargo nextest run --retries 0 -p flowtilla-families \
  -E 'binary(/qwen4_encoding/)' >> "$PLANTS/p2.log" 2>&1
p2_enc_rc=$?
echo "p2 cargo rc=$p2_tok_rc $p2_enc_rc"
verdict p2-q8-must-fail "$PLANTS/p2.log"
cp "$PLANTS/p2-tok.orig" "$TOK"
cp "$PLANTS/p2-enc.orig" "$ENC"
[ "$(md5sum "$TOK" | cut -d' ' -f1)" = "$md5_p2_tok" ] || { echo "p2: md5 mismatch for $TOK"; exit 1; }
[ "$(md5sum "$ENC" | cut -d' ' -f1)" = "$md5_p2_enc" ] || { echo "p2: md5 mismatch for $ENC"; exit 1; }
echo "p2: restored, md5 $md5_p2_tok / $md5_p2_enc"

# ---------------------------------------------------------------- plant 3
# A Bpe that ignores type 3 as special -> the reserved-token test FAILS under
# the MXFP8 pack (the control literal no longer matches as one id).
cp "$BPE" "$PLANTS/p3-bpe.orig"
md5_p3_bpe=$(md5sum "$BPE" | cut -d' ' -f1)
patch "$BPE" 'if *ty != 3 && *ty != 4 {' 'if *ty != 4 {'
FLOWTILLA_QWEN4_PACK="$FLOWTILLA_QWEN4_PACK_MXFP8" \
  cargo nextest run --retries 0 -p flowtilla-models \
  -E 'test(/reserved_token_is_one_id_when_the_pack_marks_it_control/)' > "$PLANTS/p3.log" 2>&1
echo "p3 cargo rc=$?"
verdict p3-reserved-token-mxfp8-must-fail "$PLANTS/p3.log"
cp "$PLANTS/p3-bpe.orig" "$BPE"
[ "$(md5sum "$BPE" | cut -d' ' -f1)" = "$md5_p3_bpe" ] || { echo "p3: md5 mismatch for $BPE"; exit 1; }
echo "p3: restored, md5 $md5_p3_bpe"

echo "all plants done"

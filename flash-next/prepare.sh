#!/bin/sh
# One-time model preparation (docker compose run --rm prepare), as ExTV's prepare.sh does for UD-IQ3_XXS:
# the dense pack, the MTP draft runtime from the base model's draft head, the Sharp template tokenizer
# directory, and the header patch that lets Strata v0.2.1 load Unsloth's Q8_0 PLE table. Skips what exists.
set -eu
cd /opt/strata
PY=.venv/bin/python
SHARD1=/models/UD-IQ3_XXS/Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00004.gguf
PACK=/data/pack
[ -f "$SHARD1" ] || { echo "missing $SHARD1" >&2; exit 1; }
if [ ! -f "$PACK/dense.bin" ]; then
    # 195 Q8_0 hyper-connection tensors rounded to the BF16 the engine reads
    $PY tools/iq_pack.py --gguf "$SHARD1" --out "$PACK" --compat-bf16
fi
if [ ! -f /data/mtp/rt/experts.bin ]; then
    $PY tools/mtp_fetch.py fetch --out /data/mtp
    $PY tools/mtp_pack.py --src /data/mtp --experts q2_0 --out /data/mtp/mtp-q2_0.gguf
    $PY tools/mtp_rt.py --gguf /data/mtp/mtp-q2_0.gguf --out /data/mtp/rt
    cp data/draft_vocab.bin /data/mtp/rt/draft_vocab.bin
fi
# Strata renders <tokenizer dir>/chat_template.jinja; the link points at the mounted Sharp template.
rm -rf "$PACK/tokenizer-sharp"
cp -r "$PACK/tokenizer" "$PACK/tokenizer-sharp"
ln -sf /templates/sharp-xhigh.jinja "$PACK/tokenizer-sharp/chat_template.jinja"
python3 tools/ple_header_patch.py /models/ple-q8_0.gguf
echo "pack, MTP draft runtime, Sharp tokenizer directory and PLE table are ready"

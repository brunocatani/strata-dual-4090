#!/usr/bin/env bash
# Downloads the model files this setup uses into ./models (about 140 GB): Unsloth's UD-IQ3_XXS GGUF set and Q8_0 PLE
# table, the vision projector and the refusal-direction control vector. 16 parallel byte ranges per file, pinned
# revisions, SHA-256 checked. Re-runnable.
set -euo pipefail
DEST=$(cd "$(dirname "$0")" && pwd)/models
mkdir -p "$DEST/UD-IQ3_XXS"
U=unsloth/Qwen3.8-Flash-Next-GGUF@084c631ac221016019d6e0a863afe92d90edd3b0
I=ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF@ed59f92082b1e93c0e96d60a8b11aab089b52f09
A=alesha-pro/Qwen3.8-Flash-Next-abliterated-GSQ-RCO-Strata-GGUF@d4af3be5701549435e0770d625f79dd2def1358f
FILES=(
"$A|Huihui-Qwen3.8-Flash-Next-refusal-direction-r.gguf|Huihui-Qwen3.8-Flash-Next-refusal-direction-r.gguf|59f9ae8b4372107ae79044278a4406bdfe8f8861fe599aa5848515f0d072be38"
"$I|mmproj-Qwen3.8-Flash-Next-BF16.gguf|mmproj-Qwen3.8-Flash-Next-BF16.gguf|b1a82259702816a5330d7bd7607cd9676b11780e79ff7348c21103ff3ce49bd0"
"$U|UD-IQ3_XXS/Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00004.gguf|UD-IQ3_XXS/Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00004.gguf|9d5644b371ffac921427c8021cc7242dab8e3ba37d7b48d1e79fe3770fbf9915"
"$U|UD-IQ3_XXS/Qwen3.8-Flash-Next-UD-IQ3_XXS-00003-of-00004.gguf|UD-IQ3_XXS/Qwen3.8-Flash-Next-UD-IQ3_XXS-00003-of-00004.gguf|ef8f14e790ab471b363f146d5e8664eefbaf03e5776f317a1fb96a2bc7707b07"
"$U|UD-IQ3_XXS/Qwen3.8-Flash-Next-UD-IQ3_XXS-00004-of-00004.gguf|UD-IQ3_XXS/Qwen3.8-Flash-Next-UD-IQ3_XXS-00004-of-00004.gguf|5de8b5dbf89409acc39468decafd4a4a95b13c29d88a14b0356107897829ec36"
"$U|UD-IQ3_XXS/Qwen3.8-Flash-Next-UD-IQ3_XXS-00002-of-00004.gguf|UD-IQ3_XXS/Qwen3.8-Flash-Next-UD-IQ3_XXS-00002-of-00004.gguf|aacaff3bdb9032c2c3be428167930809735f65d3cfb204eba07d85e421e7ddf4"
"$U|engram/Qwen3.8-Flash-Next-engram-Q8_0.gguf_file|ple-q8_0.gguf|e3d76a2747c1fe53e3420d1bb7fd9593aafd03035fee4926317db80ad5c5296a"
)
N=16
for entry in "${FILES[@]}"; do
  IFS='|' read -r repo_rev path out sha <<<"$entry"
  repo=${repo_rev%@*}; rev=${repo_rev#*@}; target=$DEST/$out
  if [ -f "$target" ] && [ -f "$target.verified" ]; then echo "have   $out"; continue; fi
  url=https://huggingface.co/$repo/resolve/$rev/$path
  head=$(curl -sI "$url")
  loc=$(printf '%s' "$head" | tr -d '\r' | awk 'tolower($1)=="location:"{print $2; exit}')
  size=$(printf '%s' "$head" | tr -d '\r' | awk 'tolower($1)=="x-linked-size:"{print $2; exit}')
  [ -n "$loc" ] || loc=$url
  case "$loc" in /*) loc=https://huggingface.co$loc ;; esac
  [ -n "$size" ] || size=$(curl -sIL "$loc" | tr -d '\r' | awk 'tolower($1)=="content-length:"{v=$2} END{print v}')
  echo "fetch  $out ($size bytes)"
  step=$(( (size + N - 1) / N )); pids=()
  for i in $(seq 0 $((N-1))); do
    s=$(( i * step )); e=$(( s + step - 1 )); [ $e -ge $size ] && e=$(( size - 1 ))
    want=$(( e - s + 1 ))
    if [ -f "$target.part$i" ] && [ "$(stat -c %s "$target.part$i")" = "$want" ]; then continue; fi
    curl -sf --retry 5 --retry-all-errors -r "$s-$e" -o "$target.part$i" "$loc" & pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p"; done
  for i in $(seq 0 $((N-1))); do
    s=$(( i * step )); e=$(( s + step - 1 )); [ $e -ge $size ] && e=$(( size - 1 ))
    [ "$(stat -c %s "$target.part$i")" = "$(( e - s + 1 ))" ] || { echo "part $i of $out has the wrong size" >&2; exit 1; }
  done
  cat $(for i in $(seq 0 $((N-1))); do echo "$target.part$i"; done) > "$target.tmp"
  rm -f "$target".part*
  got=$(sha256sum "$target.tmp" | cut -d' ' -f1)
  [ "$got" = "$sha" ] || { echo "sha256 mismatch for $out: $got" >&2; rm -f "$target.tmp"; exit 1; }
  mv "$target.tmp" "$target"; echo "$sha  $out" > "$target.verified"; echo "ok     $out"
done
echo "all files downloaded and verified in $DEST"

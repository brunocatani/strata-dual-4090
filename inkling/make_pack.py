r"""Pack an Inkling-2-Mini fine-tune's Hugging Face weights into a Strata `.strata` file.

Usage: python make_pack.py <model-00001-of-00001.safetensors> <base.strata> <out.strata>

Needs Python 3.14 (compression.zstd) and numpy.

Strata publishes a pack only for the original model: Inkling-2-Mini-SQ-20.strata (strata-engine/Inkling-2-Mini-Strata
on Hugging Face), which holds the official weights unchanged (dense tensors as BF16 or widened to F32, experts in
their NVFP4 / MXFP8 bytes). A fine-tune that keeps the architecture and the quantization (nokeepai/Inkling-2-Mini-Unbound
does) packs the same way, so this copies the base pack and replaces every language-model weight with the fine-tune's. The base is SQ-20
or any pack made from it, such as the previous Unbound version: its manifest, expert directory, drafter and
self-check sections are kept, and Unbound ships the original drafter (mtp.safetensors) and vision tower.

One expert's bytes, as the engine's own safetensors loader lays them out (ink_safetensors_loader.h):
  NVFP4 layers: float32 [w13 amax, w13 denominator, w2 amax, w2 denominator], w13, w13 scales, w2, w2 scales
  MXFP8 layers: w13, w13 scales, w2, w2 scales
zero-padded to the size the expert directory gives.
"""
import collections, hashlib, json, struct, sys
from compression import zstd
from pathlib import Path

import numpy as np

PAGE = 4096
SECTION = struct.Struct("<QQ32sIIQ")    # file offset, bytes, sha256, id, flags, reserved
EXPERT = struct.Struct("<HBBHHQIIII")   # expert id, w13 code, w2 code, cluster, flags, body offset, body bytes, w2 offset, 2 unused
NVFP4_CODE = 15
CHUNK = 64 << 20


def chunks(f, offset, size, step=CHUNK):
    f.seek(offset)
    while size > 0:
        data = f.read(min(size, step))
        size -= len(data)
        yield data


class Weights:
    def __init__(self, path):
        self.f = open(path, "rb")
        n = struct.unpack("<Q", self.f.read(8))[0]
        self.tensors = json.loads(self.f.read(n))
        self.tensors.pop("__metadata__", None)
        self.start = 8 + n
        end = self.start + max(t["data_offsets"][1] for t in self.tensors.values())
        if Path(path).stat().st_size != end:
            sys.exit(f"{path} is {Path(path).stat().st_size} bytes; its header describes {end} (incomplete download?)")

    def span(self, name):
        begin, end = self.tensors[name]["data_offsets"]
        return self.start + begin, end - begin

    def part(self, name, index, count):
        """The index-th of count equal slices of a tensor: one expert's share of a per-layer tensor."""
        offset, size = self.span(name)
        self.f.seek(offset + index * (size // count))
        return self.f.read(size // count)


def dense(w, t):
    """A dense tensor's bytes in the pack's format, in chunks the size chunks() gives for the pack's copy."""
    source = w.tensors[t["name"]]["dtype"]
    widen = t["format"] == "F32" and source == "BF16"
    offset, size = w.span(t["name"])
    if (t["format"] != source and not widen) or size * (2 if widen else 1) != t["bytes"]:
        sys.exit(f"{t['name']}: the pack holds {t['format']} x {t['bytes']} bytes, the weights have {source} x {size}")
    for data in chunks(w.f, offset, size, CHUNK // 2 if widen else CHUNK):
        yield (np.frombuffer(data, "<u2").astype("<u4") << 16).tobytes() if widen else data


def main(source, base_path, out):
    w = Weights(source)
    with open(base_path, "rb") as base, open(out, "wb") as o:
        frame = bytearray(base.read(PAGE))
        sections = [list(SECTION.unpack_from(frame, 0x10 + SECTION.size * i)) for i in range(6)]
        (off0, len0), (off1, len1), (off3, _), (off4, len4) = (sections[i][:2] for i in (0, 1, 3, 4))
        base.seek(off0)
        manifest = json.loads(zstd.decompress(base.read(len0)))
        per_layer = manifest["num_experts_per_layer"]
        base.seek(off3)
        directory = base.read(EXPERT.size * manifest["num_physical_layers"] * per_layer)
        o.write(frame)

        # Section 1: the dense tensors. Everything between them (the drafter's tensors, padding) is the base's.
        sha1, pos, changed = hashlib.sha256(), 0, collections.Counter()
        for t in sorted(manifest["trunk_tensors"], key=lambda t: t["offset"]):
            for data in chunks(base, off1 + pos, t["offset"] - pos):
                sha1.update(data); o.write(data)
            same = True
            for new, old in zip(dense(w, t), chunks(base, off1 + t["offset"], t["bytes"]), strict=True):
                same &= new == old
                sha1.update(new); o.write(new)
            if not same:
                changed[".".join(p for p in t["name"].split(".") if not p.isdigit())] += 1
            pos = t["offset"] + t["bytes"]
        for data in chunks(base, off1 + pos, len1 - pos):
            sha1.update(data); o.write(data)
        print(f"dense tensors: {sum(changed.values())} of {len(manifest['trunk_tensors'])} differ from the base")
        for name, n in sorted(changed.items()):
            print(f"  {n:3d} x {name}")

        for data in chunks(base, off1 + len1, off4 - off1 - len1):
            o.write(data)

        # Section 4: the experts, in the directory's order, which is their order in the file.
        sha4, codes, scales = hashlib.sha256(), 0, 0
        for i in range(len(directory) // EXPERT.size):
            expert, code, _, _, _, body_offset, body_bytes, w2_offset, _, _ = EXPERT.unpack_from(directory, EXPERT.size * i)
            q = f"model.llm.layers.{i // per_layer}.mlp.experts."
            names = ["w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"]
            nvfp4 = q + "w13_weight_amax" in w.tensors
            if nvfp4:
                names = ["w13_weight_amax", "w13_weight_outer_scale_denominator", "w2_weight_amax", "w2_weight_outer_scale_denominator"] + names
            parts = [w.part(q + n, 0 if n.endswith("denominator") else expert, 1 if n.endswith("denominator") else per_layer) for n in names]
            body = b"".join(parts)
            if (nvfp4 != (code == NVFP4_CODE) or len(body) - len(parts[-1]) - len(parts[-2]) != w2_offset
                    or not 0 <= body_bytes - len(body) < PAGE or o.tell() != off4 + body_offset):
                sys.exit(f"layer {i // per_layer} expert {expert}: the weights do not fit the pack's layout for this expert")
            w13_end, w2_end = w2_offset - len(parts[-3]), w2_offset + len(parts[-2])
            head = w13_end - len(parts[-4])
            body += bytes(body_bytes - len(body))
            base.seek(off4 + body_offset)
            old = base.read(body_bytes)
            codes += body[head:w13_end] != old[head:w13_end] or body[w2_offset:w2_end] != old[w2_offset:w2_end]
            scales += (body[:head], body[w13_end:w2_offset], body[w2_end:]) != (old[:head], old[w13_end:w2_offset], old[w2_end:])
            sha4.update(body); o.write(body)
            if i % per_layer == per_layer - 1:
                print(f"layer {i // per_layer}: experts written", flush=True)
        n = len(directory) // EXPERT.size
        print(f"experts: weight codes differ from the base in {codes} of {n}, scales in {scales} of {n}")

        for data in chunks(base, off4 + len4, Path(base_path).stat().st_size - off4 - len4):
            o.write(data)
        sections[1][2], sections[4][2] = sha1.digest(), sha4.digest()
        for i, s in enumerate(sections):
            SECTION.pack_into(frame, 0x10 + SECTION.size * i, *s)
        o.seek(0)
        o.write(frame)
    print(f"wrote {out}")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])

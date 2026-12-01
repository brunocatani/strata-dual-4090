"""Checks for the patched strata-inkling engine, run against a running Strata server (any OpenAI-compatible server
works for the timings).

  bench   prefill speed on a ~31K and a ~85K token prompt, plus a 120-token greedy answer whose SHA-256 is printed:
          run it once on the release (or previous) engine and once on the patched one; the hashes must be equal.
  conv1   a ~85K token conversation with a picture, two turns (first one cold, second one from the cache); the two
          answers go to --answers FILE, because the engine reuses its cache only when the history sent back holds
          exactly what it generated.
  conv2   run after restarting the engine (with --kv-save): two more turns of the same conversation (answers read
          from --answers FILE); the first one must report cached tokens (restored from disk) and answer about the
          picture. Delete the answers file afterwards.

python3 validate.py bench|conv1|conv2 --url http://127.0.0.1:25369/v1 --model inkling-2-mini-sq-20 [--key KEY] \
        [--image PIC.jpg --answers FILE]
Every run replaces the conversation the engine holds (and its disk copy with --kv-save).
"""
import argparse, base64, hashlib, json, random, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["bench", "conv1", "conv2"])
ap.add_argument("--url", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--image")
ap.add_argument("--key")
ap.add_argument("--answers")
a = ap.parse_args()

random.seed(11)
W = ["harbor", "signal", "copper", "winter", "ledger", "orchard", "basalt", "meridian", "lantern", "cobalt"]
REC = [f"Record {i}: station {random.randint(100, 999)} logged {random.choice(W)} and {random.choice(W)} at "
       f"{random.randint(0, 23):02d}:{random.randint(0, 59):02d}." for i in range(12000)]


def ask(msgs, max_tokens):
    body = {"model": a.model, "messages": msgs, "max_tokens": max_tokens, "reasoning_effort": "none", "temperature": 0}
    h = {"Content-Type": "application/json", **({"Authorization": f"Bearer {a.key}"} if a.key else {})}
    t = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(f"{a.url}/chat/completions", data=json.dumps(body).encode(), headers=h), timeout=3600))
    u = r["usage"]
    return time.time() - t, u, (u.get("prompt_tokens_details") or {}).get("cached_tokens"), r["choices"][0]["message"]["content"]


def conversation():
    lines = REC[:4200]
    lines.insert(1500, "Record X: the vault code is PLUM-9036.")
    img = base64.b64encode(open(a.image, "rb").read()).decode()
    return [{"role": "user", "content": "\n".join(lines) + "\n\nRemember these records."},
            {"role": "assistant", "content": "I have read the records."},
            {"role": "user", "content": [{"type": "text", "text": "Describe this picture in one sentence."},
                                         {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + img}}]}]


def turn(msgs, tag):
    dt, u, cached, ans = ask(msgs, 60)
    print(f"{tag:<8} {dt:6.1f} s  prompt {u['prompt_tokens']}  cached {cached}  | {ans.strip()[:80]!r}", flush=True)
    msgs.append({"role": "assistant", "content": ans})
    return ans


if a.mode == "bench":
    for n in (1600, 4250):
        dt, u, _, ans = ask([{"role": "user", "content": f"[{time.time()}]\n" + "\n".join(REC[:n]) + "\n\nWhat is Record 5's station? Number only."}], 8)
        print(f"prefill {u['prompt_tokens']} tok  {dt:5.1f} s  ({u['prompt_tokens'] / dt:.0f} tok/s)  answer {ans.strip()!r} (expected 769)")
    dt, u, _, ans = ask([{"role": "user", "content": "\n".join(REC[:4250]) + "\n\nList records 0 to 11 as 'n: station, time', one per line."}], 120)
    print(f"greedy answer: {u['completion_tokens']} tok in {dt:.1f} s, sha256 {hashlib.sha256(ans.encode()).hexdigest()[:16]}")
elif a.mode == "conv1":
    m = conversation()
    first = turn(m, "turn 1")
    m.append({"role": "user", "content": "What is the vault code? Answer with the code only."})
    second = turn(m, "turn 2")
    open(a.answers, "w", encoding="utf-8").write(json.dumps([first, second]))
    print("now restart the engine, then run conv2")
else:
    first, second = json.loads(open(a.answers, encoding="utf-8").read())
    m = conversation()
    m.append({"role": "assistant", "content": first})
    m.append({"role": "user", "content": "What is the vault code? Answer with the code only."})
    m.append({"role": "assistant", "content": second})
    m.append({"role": "user", "content": "Name the main subject of the picture in three words or fewer."})
    turn(m, "turn 3")
    m.append({"role": "user", "content": "Which station logged Record 7? Answer with the number only."})
    turn(m, "turn 4")
    print("turn 3 must show cached tokens (about the whole conversation) and a short time, and name what the picture shows; turn 4 answers 294")

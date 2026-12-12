"""Fast sanity checks at the start of the hardening job (segmentation, letters, step time)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from method.token_distill import Frozen, NewTokenSegmenter, load_pool, make_example, window_text, batch_tensors, td_loss, initial_embeddings  # noqa: E402

fz = Frozen(str(ROOT / "data/downloads/Qwen3-1.7B"), torch.device("cuda:0"))
print("tokenizer len", len(fz.tok), "embedding rows", fz.n_rows, flush=True)
for k in "ABCD":
    assert len(fz.tok(" " + k, add_special_tokens=False)["input_ids"]) == 1
for domain in ("biomedical", "french"):
    tokens, pairs = load_pool(ROOT / f"data/{domain}_token_contexts.json", 25)
    seg = NewTokenSegmenter(fz.tok, tokens, fz.n_rows)
    single = [t for t in tokens if len(fz.tok(t, add_special_tokens=False)["input_ids"]) < 2]
    print(f"[{domain}] {len(tokens)} tokens; single-subtoken (should be 0): {single[:10]}", flush=True)
    sub_lens = [len(fz.tok(t, add_special_tokens=False)["input_ids"]) for t in tokens]
    print(f"[{domain}] mean subtokens per new token {sum(sub_lens) / len(sub_lens):.2f}", flush=True)
    hit, n, lens = 0, 0, []
    for row, text in pairs[::50]:
        w = window_text(seg, text, row, 50, 10)
        enc = seg.encode(w)
        n += 1
        hit += int(row in enc["rows"])
        lens.append(len(enc["teacher"]))
    print(f"[{domain}] target replaced in {hit}/{n} windows; mean window length {sum(lens) / len(lens):.1f}", flush=True)
    assert hit >= 0.95 * n, "segmentation does not find the target tokens"
    qs = json.loads((ROOT / f"eval/test/data/{domain}_questions.json").read_text())["questions"]
    k = 0
    for q in qs[:200]:
        enc = seg.encode(q["question"] + "\n" + "\n".join(q["choices"]))
        k += int(any(r >= 0 for r in enc["rows"]))
    print(f"[{domain}] test questions with a new token (first 200): {k}", flush=True)
    ex = [e for e in (make_example(seg, window_text(seg, t, r, 50, 10)) for r, t in pairs[:64]) if e]
    emb = torch.nn.Parameter(initial_embeddings(fz, tokens, "mean", 0).cuda())
    opt = torch.optim.AdamW([emb], lr=1e-3, weight_decay=0)
    torch.cuda.synchronize(); t0 = time.time()
    for i in range(4):
        b = ex[i * 16:(i + 1) * 16]
        loss = td_loss(fz, emb, batch_tensors(fz, b), "last", len(b))
        opt.zero_grad(); loss.backward(); opt.step()
    torch.cuda.synchronize()
    print(f"[{domain}] TD step time {(time.time() - t0) / 4:.3f}s, loss {loss.item():.4f}", flush=True)

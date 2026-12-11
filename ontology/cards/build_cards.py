"""Build ontology/cards/* from ontology/index.json + TECHNIQUES.md + repos/*.yaml.
Rule-based, multi-assignment by design: category default modules + keyword additions.
Nothing is dropped: every id in TECHNIQUES.md ∪ index.json gets >=1 bucket.
Manual overrides live in OVERRIDE (id -> modules) and NONE (id -> reason).
Run: python ontology/cards/build_cards.py   then: tfa card coverage
"""
import json, re, glob, os, collections, yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
O = os.path.join(ROOT, "ontology")
OUT = os.path.join(O, "cards")
MODULES = ["sim", "obs", "policy", "algo", "runner", "datapath", "verify"]
BUCKETS = MODULES + ["v2", "none"]

CAT = {
 "diagnose": ["verify"], "measurement": ["verify"], "verification": ["verify"],
 "kernel-structure": ["sim", "obs", "policy"], "memory-layout": ["sim", "obs", "policy"],
 "registers-occupancy": ["sim", "obs", "policy"], "divergence": ["sim", "obs"],
 "vectorization": ["sim", "obs", "policy"], "simd-intrinsics": ["sim", "obs", "datapath"],
 "cache-blocking": ["sim", "policy"], "kernel-fusion": ["sim", "obs", "policy"],
 "codegen": ["sim", "obs", "policy"], "jit-compilation": ["sim", "policy", "runner"],
 "autotuning": ["sim", "policy", "verify"], "gpu-residency": ["sim", "obs", "runner"],
 "precision": ["sim", "policy", "verify"], "tensor-cores": ["policy"],
 "low-precision-training": ["policy", "algo"], "quantization": ["policy"], "sparsity": ["policy"],
 "attention-kernels": ["v2"], "kv-cache": ["v2"], "speculative-decoding": ["v2"],
 "memory-saving": ["policy", "algo"],
 "thread-sync-reduction": ["runner"], "launch-sync": ["runner"], "async-pipelining": ["runner", "datapath"],
 "communication-overlap": ["runner"], "multi-device": ["runner"], "parallelism-data": ["runner"],
 "parallelism-model": ["runner"], "cpu-parallel": ["runner", "sim"], "scheduling-batching": ["runner"],
 "data-pipeline": ["datapath"], "preprocessing-reduction": ["datapath", "obs"],
 "postprocessing-reduction": ["datapath"],
 "convergence-control": ["sim", "algo"], "optimizer-design": ["algo"], "training-loop": ["algo", "runner"],
 "hyperparameter-optimization": ["algo"], "warm-start-continuation": ["sim", "algo"],
 "algo-selection": ["sim", "algo"], "gradient-based": ["algo", "sim"], "gradient-free": ["algo"],
 "surrogate-optimization": ["algo", "sim"], "multi-objective": ["algo"],
 "problem-structure": ["sim"], "model-reduction": ["sim"], "linear-algebra": ["sim", "policy"],
 "integrator-solver": ["sim"], "contact-collision": ["sim"], "sim-porting": ["sim"],
 "env-vectorization": ["sim", "obs", "runner"], "differentiation": ["sim", "algo"],
}
KW = {
 "obs": r"reward|observ|terminat|auto-?reset|\breset|episode|관측|보상|종료|리셋|에피소드",
 "sim": r"physics|contact|collision|integrat|rigid|solver|aero|dynamics|substep|물리|적분|접촉|충돌|공력|동역학|시뮬",
 "policy": r"\bmlp|gemm|matmul|weight|neural|network|actor|critic|cublas|cutlass|가중치|행렬곱|신경망|정책망",
 "algo": r"optimi[sz]er|adam|learning.rate|\blr\b|\bgae\b|\bppo\b|advantage|\bloss|grad(ient)?.clip|replay|sample.effic|옵티마이저|학습률|손실|어드밴티지",
 "runner": r"cuda.?graph|stream|\bevent|overlap|async|\bsync|nccl|all-?reduce|multi-gpu|\block|동기화|겹침|비동기|스트림|그래프 캡처",
 "datapath": r"logg|checkpoint|\beval|dataloader|data.load|\bdisk|\bfile|serializ|로깅|로그|체크포인트|디스크|(?<!프로)파일|적재",
 "verify": r"benchmark|profil|\btest|determin|nsight|regression|\bnan\b|measure|측정|검증|결정론|프로파일|벤치",
}
V2_STRONG = r"\bkv\b|kv-|attention|\battn|token|\bmoe\b|mixture.of.expert|speculative|decod|prefill|\blora|transformer|\bllm|prompt|vocab|\brope\b|paged|beam.search|serving|inference.server|어텐션|토큰|프롬프트|디코딩|프리필|서빙|언어 ?모델"
LLM_DOMAINS = {"llm-training", "llm-inference", "llm-finetuning"}
OVERRIDE = {}   # id -> list of buckets (replaces rule result)
NONE = {       # id -> reason (truly not about training speed in any domain)
    "formal-verification-cdc": "FPGA RTL clock-domain-crossing formal proof; no software training path",
    "iterative-butterfly-twiddle-rom": "FPGA FFT hardware ROM/shift design; not a CPU/GPU training technique",
    "immediate-mesh-batching": "UI text glyph draw-call batching for rendering; no training-loop effect",
    "recoverable-hot-reload-loop": "interactive visualization hot-reload dev loop; not a training speed lever",
}
# id matched the LLM regex but the mechanism is generic: keep v1 modules + v2 tag
WEAKEN = {"computed-codebook-decode", "learned-cost-model-beam-search", "measured-beam-search-early-stop",
          "speculative-parallel-eval-cancel", "encode-once-decode-many", "batched-paged-ingestion",
          "expiring-token-cache", "paged-optimizer-unified-memory"}

def main():
    idx = json.load(open(os.path.join(O, "index.json"), encoding="utf8"))["techniques"]
    tmd = open(os.path.join(O, "TECHNIQUES.md"), encoding="utf8").read()
    trows = {m[0]: (m[1], m[2]) for m in re.findall(r"^\| ([a-z0-9][^ |]*) \| ([^|]*?) \| ([^|]*?) \|", tmd, re.M) if m[0] != "id"}
    uses = collections.defaultdict(list); rdom = {}; rclaim = {}
    for f in sorted(glob.glob(os.path.join(O, "repos", "*.yaml"))):
        r = yaml.safe_load(open(f, encoding="utf8")) or {}
        rn = r.get("repo", os.path.basename(f)); rdom[rn] = set(r.get("domains") or []); rclaim[rn] = bool(r.get("speed_claims"))
        for t in r.get("techniques") or []:
            if isinstance(t, dict) and t.get("id"):
                uses[t["id"]].append((rn, t.get("training_use") or "", t.get("name") or ""))
    ids = sorted(set(trows) | set(idx))
    cmap, info = {}, {}
    for i in ids:
        e = idx.get(i, {})
        cat = e.get("category") or trows.get(i, ("", ""))[0].strip()
        name = e.get("name") or trows.get(i, ("", ""))[1].strip()
        repos = e.get("repos") or [u[0] for u in uses[i]]
        tu = next((u[1] for u in uses[i] if u[1]), "")
        text = " ".join([i.replace("-", " "), i, name, tu]).lower()
        doms = set().union(*[rdom.get(r, set()) for r in repos]) if repos else set()
        if i in NONE:
            mods, reason = ["none"], NONE[i]
        elif i in OVERRIDE:
            mods, reason = list(OVERRIDE[i]), ""
        else:
            mods = list(CAT.get(cat, ["sim", "runner"]))
            strong = cat in ("attention-kernels", "kv-cache", "speculative-decoding") or re.search(V2_STRONG, i.replace("-", " "))
            if i in WEAKEN: strong = None
            weak = (i in WEAKEN) or re.search(V2_STRONG, name.lower())
            for m, pat in KW.items():
                if re.search(pat, text) and m not in mods:
                    mods.append(m)
            reason = ""
            if strong:
                mods = ["v2"]; reason = "LLM-specific (attention/KV/token/MoE/decoding/serving)"
            elif weak:
                mods.append("v2"); reason = "described in LLM terms; mechanism kept in v1 modules too"
            elif doms and doms <= LLM_DOMAINS:
                mods.append("v2"); reason = "evidence only from LLM repos; kept in v1 modules too"
        mods = [b for b in BUCKETS if b in mods]
        cmap[i] = {"modules": mods, "reason_if_v2_or_none": reason}
        claim = any(rclaim.get(r) for r in repos)
        ev = next((r for r in repos if rclaim.get(r)), repos[0] if repos else "TECHNIQUES.md seed")
        how = tu or name
        w = how.split()
        how = " ".join(w[:20]) + (" …" if len(w) > 20 else "")
        info[i] = dict(cat=cat or "uncategorized", n=len(repos), claim=claim, ev=ev, how=how.replace("\n", " "))
    # card_map.yaml
    with open(os.path.join(OUT, "card_map.yaml"), "w", encoding="utf8", newline="\n") as f:
        f.write("# generated by ontology/cards/build_cards.py — id -> buckets. Coverage: tfa card coverage\n")
        for i in ids:
            m = cmap[i]
            f.write(f"{i}:\n  modules: [{', '.join(m['modules'])}]\n  reason_if_v2_or_none: {json.dumps(m['reason_if_v2_or_none'], ensure_ascii=False)}\n")
    counts = {}
    for b in BUCKETS:
        mem = [i for i in ids if b in cmap[i]["modules"]]
        counts[b] = len(mem)
        groups = collections.defaultdict(list)
        for i in mem: groups[info[i]["cat"]].append(i)
        lines = [f"# card: {b} ({len(mem)} techniques)", "",
                 "Review EVERY line. Apply all that fit; for skipped ones note why in the design contract.", ""]
        for g in sorted(groups, key=lambda g: (-len(groups[g]), g)):
            lines += [f"## {g} ({len(groups[g])})", ""]
            for i in sorted(groups[g], key=lambda i: (-info[i]["n"], not info[i]["claim"], i)):
                d = info[i]
                extra = f" [{cmap[i]['reason_if_v2_or_none']}]" if b == "none" else ""
                lines.append(f"- [ ] {i} — {d['how']} (repos: {d['n']}, evidence: {d['ev']}){extra}")
            lines.append("")
        open(os.path.join(OUT, f"{b}.md"), "w", encoding="utf8", newline="\n").write("\n".join(lines))
    multi = sum(1 for i in ids if len([m for m in cmap[i]["modules"] if m in MODULES]) > 1)
    print(json.dumps({"ids": len(ids), "techniques_md": len(trows), "index": len(idx),
                      "only_in_md": sorted(set(trows) - set(idx)), "only_in_index": sorted(set(idx) - set(trows)),
                      "counts": counts, "multi_module": multi}, ensure_ascii=False))

if __name__ == "__main__":
    main()

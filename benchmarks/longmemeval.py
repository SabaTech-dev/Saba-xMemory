"""
LongMemEval-S benchmark for xMemory (FASE 0 ancla pública, card 0566d45d).

Dataset: xiaowu0162/longmemeval-cleaned (HuggingFace) — longmemeval_s_cleaned.json
(~15MB; el original xiaowu0162/longmemeval está DEPRECATED por sesiones ruidosas).
LongMemEval-S: ~500 instancias, tipos: single-session-user, multi-session,
temporal-reasoning, knowledge-update, abstention.

Aislamiento por instancia: cada pregunta usa bank propio
(bank_id=longmemeval-s-<qid>) — el haystack de una instancia NO debe
contaminar el recall de otra. Modo full = 500 banks (lento por diseño;
optimizaciones pre-rerank/RRF van en FASE 1+ contra este harness).

Uso:
  .venv/bin/python longmemeval.py --dry          # descarga + stats schema (sin LLM)
  .venv/bin/python longmemeval.py --smoke        # 10 instancias end-to-end
  .venv/bin/python longmemeval.py [--limit N]    # completo (o subset)

Estado: WIP FASE 0 — loader + --dry; eval end-to-end pendiente de smoke
(gated XM_LLM_API_KEY / endpoints auth).
"""
import argparse
import json

from common import DATA_DIR, BenchRunner, save_results, summarize

DATASET_URL = (
    "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/"
    "resolve/main/longmemeval_s_cleaned.json"
)
DATASET_PATH = DATA_DIR / "longmemeval_s_cleaned.json"


def load_dataset() -> list:
    if not DATASET_PATH.exists():
        import requests

        print(f"downloading {DATASET_URL} ...", flush=True)
        DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
        with requests.get(DATASET_URL, stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(DATASET_PATH, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
    print(f"parsing {DATASET_PATH.stat().st_size} bytes ...", flush=True)
    return json.loads(DATASET_PATH.read_text())


def instance_messages(inst: dict) -> list[dict]:
    """haystack_sessions -> mensajes [{text, context}] (defensivo: schema puede variar)."""
    out = []
    for sess in inst.get("haystack_sessions") or []:
        if not isinstance(sess, list):
            continue
        for t in sess:
            if not isinstance(t, dict):
                continue
            text = t.get("content") or ""
            if not text:
                continue
            date = t.get("session_date") or t.get("timestamp") or ""
            ctx = f"[{t.get('role', 'user')}]" + (f"[{date}]" if date else "")
            out.append({"text": text, "context": ctx})
    return out


def instance_qa(inst: dict) -> dict:
    return {
        "question": inst.get("question") or "",
        "answer": inst.get("answer") or "",
        "options": inst.get("choices"),
        "category": inst.get("question_type") or "unknown",
        "qid": str(inst.get("question_id") or ""),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry", action="store_true", help="descarga + stats de schema, sin LLM ni DB")
    ap.add_argument("--smoke", action="store_true", help="primeras 10 instancias end-to-end")
    ap.add_argument("--limit", type=int, default=None, help="primeras N instancias")
    args = ap.parse_args()

    data = load_dataset()
    print(f"instancias: {len(data)}")
    qtypes: dict = {}
    for inst in data:
        qt = inst.get("question_type") or "unknown"
        qtypes[qt] = qtypes.get(qt, 0) + 1
    print("por tipo:", json.dumps(qtypes, indent=2))

    if args.dry:
        if data:
            print("claves instancia[0]:", sorted(k for k in data[0].keys()))
            sess = data[0].get("haystack_sessions") or []
            n_turns = sum(len(s) for s in sess if isinstance(s, list))
            print(f"instancia[0]: {len(sess)} sesiones, {n_turns} turns totales")
        return

    items = data[: args.limit] if args.limit else data
    if args.smoke:
        items = items[:10]

    all_records = []
    for idx, inst in enumerate(items, 1):
        qid = str(inst.get("question_id") or idx)
        runner = BenchRunner(bank_id=f"longmemeval-s-{qid}")
        runner.ensure_clean()
        msgs = instance_messages(inst)
        if not msgs:
            print(f"[{idx}/{len(items)}] {qid}: SIN sesiones (skip)", flush=True)
            continue
        runner.ingest_messages(msgs)
        records, _qa_s = runner.run_qa([instance_qa(inst)], concurrency=1)
        all_records.extend(records)
        print(f"[{idx}/{len(items)}] {qid} ok ({len(msgs)} msgs)", flush=True)

    summary = summarize(all_records)
    print("\n=== LongMemEval-S overall ===")
    print(json.dumps(summary, indent=2))
    save_results(
        "longmemeval-s",
        {
            "benchmark": "longmemeval-s-cleaned",
            "mode": "smoke" if args.smoke else "full",
            "instances": len(items),
            "summary": summary,
        },
    )


if __name__ == "__main__":
    main()

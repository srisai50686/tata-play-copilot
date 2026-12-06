import glob
import json
import os
import re
from typing import Literal, Optional

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, ValidationError

import llm_client
import mock_llm

RAW_DIR = os.path.join("data", "raw")
POL_DIR = os.path.join("data", "policies")
OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)

ALLOWED_LABELS = ["billing", "signal", "plan_change", "cancellation"]


def lc_messages_to_dicts(prompt_value):
    role_map = {"system": "system", "human": "user", "ai": "assistant"}
    return [{"role": role_map[m.type], "content": m.content} for m in prompt_value.to_messages()]


def run_client_demos():
    print("=== Task 1: Reliable Client Demonstrations ===")
    r401 = mock_llm.post(mock_llm.URL, headers={}, json={"model": "m", "messages": [{"role": "user", "content": "hi"}]})
    r404 = mock_llm.post("https://openrouter.ai/api/v1/wrong", headers={"Authorization": "Bearer x"}, json={"model": "m", "messages": [{"role": "user", "content": "hi"}]})
    print(f"(a) Missing auth status: {r401.status_code} | Wrong URL status: {r404.status_code}")

    r_len = mock_llm.post(
        mock_llm.URL,
        headers={"Authorization": "Bearer x"},
        json={"model": "m", "messages": [{"role": "user", "content": "Tell me about Tata Play plans and policies."}], "max_tokens": 5},
    )
    print(f"(b) max_tokens=5 finish_reason: {r_len.json()['choices'][0]['finish_reason']}")

    ans_alone = llm_client.call_llm([{"role": "user", "content": "What is my name?"}])
    ans_hist = llm_client.call_llm([
        {"role": "user", "content": "My name is Asha."},
        {"role": "assistant", "content": "Nice to meet you, Asha."},
        {"role": "user", "content": "What is my name?"},
    ])
    print(f"(c) Alone: '{ans_alone}' | With history: '{ans_hist}'")

    mock_llm.reset()
    stats = {"rate_limits": 0, "total_calls": 0}
    for _ in range(30):
        llm_client.call_llm([{"role": "user", "content": "Hello"}], stats=stats)
    print(f"(d) 30 calls -> rate_limits recovered: {stats['rate_limits']}, total post() calls: {stats['total_calls']}")


def run_classification():
    print("\n=== Task 2: Prompt Design & Few-Shot Classification ===")
    tickets = pd.read_csv(os.path.join(RAW_DIR, "tickets.csv"))
    readable = tickets[tickets["text"].str.strip() != "..."].copy()
    few_shot_df = pd.read_csv(os.path.join(RAW_DIR, "few_shot_examples.csv"))
    examples_block = "\n".join(f"Ticket: {r.text}\nLabel: {r.label}" for _, r in few_shot_df.iterrows())

    prompts = {
        "weak": "TICKET CLASSIFIER. Classify the ticket.",
        "zero_shot": (
            "TICKET CLASSIFIER. Classify the customer support ticket into one of the four allowed labels: "
            "billing, signal, plan_change, cancellation. Respond with only the label and do not create new labels."
        ),
        "few_shot": (
            "TICKET CLASSIFIER. Classify the customer support ticket into one of the four allowed labels: "
            "billing, signal, plan_change, cancellation. Respond with only the label and do not create new labels.\n\n"
            + examples_block
        ),
    }

    results = {}
    for mode, sys_prompt in prompts.items():
        mock_llm.reset()
        stats = {"rate_limits": 0, "total_calls": 0}
        prompt_tmpl = ChatPromptTemplate.from_messages([("system", "{sys}"), ("human", "{ticket}")])
        chain = prompt_tmpl | (lambda pv: llm_client.call_llm(lc_messages_to_dicts(pv), stats=stats)) | StrOutputParser()

        preds = [chain.invoke({"sys": sys_prompt, "ticket": txt}).strip() for txt in readable["text"]]
        results[mode] = preds
        valid_mask = [p in ALLOWED_LABELS for p in preds]
        correct_mask = [p == t for p, t in zip(preds, readable["true_category"])]
        print(
            f"{mode:10s} -> valid={sum(valid_mask)}/{len(readable)}, "
            f"correct={sum(correct_mask)}/{len(readable)} ({sum(correct_mask)/len(readable)*100:.2f}%), "
            f"rate_limits={stats['rate_limits']}"
        )

    out_df = pd.DataFrame({
        "ticket_id": readable["ticket_id"].values,
        "true_category": readable["true_category"].values,
        "zero_shot": results["zero_shot"],
        "few_shot": results["few_shot"],
    })
    out_df.to_csv(os.path.join(OUT_DIR, "ticket_classification.csv"), index=False)

    wrong = out_df[out_df["true_category"] != out_df["few_shot"]].merge(readable[["ticket_id", "text"]], on="ticket_id")
    print("\nTickets few-shot still gets wrong:")
    print(wrong.to_string(index=False))


class TicketRecord(BaseModel):
    subscriber_id: Optional[str] = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


def run_extraction():
    print("\n=== Task 3: Validated Structured Extraction with Retry ===")
    for idx, sample in enumerate([
        {"subscriber_id": "TP00001", "category": "billing", "urgency": "3", "wants_refund": True},
        {"subscriber_id": "TP00001", "category": "billing", "urgency": 9, "wants_refund": False},
        {"subscriber_id": "TP00001", "category": "refund", "urgency": 2, "wants_refund": True},
    ], 1):
        try:
            rec = TicketRecord(**sample)
            print(f"Hand-made test {idx} PASSED (coerced): {rec.model_dump()}")
        except ValidationError as e:
            err = e.errors()[0]
            print(f"Hand-made test {idx} FAILED: field={err['loc'][0]}, type={err['type']}")

    parser = PydanticOutputParser(pydantic_object=TicketRecord)
    prompt = ChatPromptTemplate.from_messages([
        ("system", "TICKET EXTRACTOR. Extract structured fields from the support ticket.\n{format_instructions}"),
        ("human", "{ticket}"),
    ]).partial(format_instructions=parser.get_format_instructions())

    tickets = pd.read_csv(os.path.join(RAW_DIR, "tickets.csv"))
    mock_llm.reset()
    stats = {"rate_limits": 0, "total_calls": 0}

    first_ok, retry_ok, manual_rev = 0, 0, 0
    invalid_json_cnt, schema_fail_cnt, urg7_cnt, bad_cat_cnt = 0, 0, 0, 0
    out_lines = []

    for _, row in tickets.iterrows():
        tid, txt = row["ticket_id"], row["text"]
        msgs = lc_messages_to_dicts(prompt.format_prompt(ticket=txt))
        status, attempts, record_obj = "manual_review", 0, None

        for attempt in range(1, 4):
            attempts = attempt
            raw_reply = llm_client.call_llm(msgs, stats=stats)
            try:
                record_obj = parser.parse(raw_reply)
                status = "valid"
                if attempt == 1:
                    first_ok += 1
                else:
                    retry_ok += 1
                break
            except Exception as exc:
                if attempt == 1:
                    try:
                        parsed_json = json.loads(raw_reply)
                        schema_fail_cnt += 1
                        if parsed_json.get("urgency") == 7:
                            urg7_cnt += 1
                        if parsed_json.get("category") not in ["billing", "signal", "plan_change", "cancellation", "other"]:
                            bad_cat_cnt += 1
                    except Exception:
                        invalid_json_cnt += 1
                msgs.append({"role": "assistant", "content": raw_reply})
                msgs.append({"role": "user", "content": f"VALIDATION ERROR: {exc}"})

        if status == "manual_review":
            manual_rev += 1

        out_lines.append(json.dumps({
            "ticket_id": tid,
            "status": status,
            "attempts": attempts,
            "record": record_obj.model_dump() if record_obj else None,
        }))

    with open(os.path.join(OUT_DIR, "ticket_extractions.jsonl"), "w") as f:
        f.write("\n".join(out_lines) + "\n")

    valid_recs = [json.loads(line)["record"] for line in out_lines if json.loads(line)["status"] == "valid"]
    wants_refund_cnt = sum(1 for r in valid_recs if r["wants_refund"])
    null_sid_cnt = sum(1 for r in valid_recs if r["subscriber_id"] is None)

    print(f"Valid on 1st attempt: {first_ok} | Valid after retry: {retry_ok} | manual_review: {manual_rev}")
    print(
        f"1st-attempt failures: {invalid_json_cnt + schema_fail_cnt} total -> "
        f"{invalid_json_cnt} non-JSON, {schema_fail_cnt} schema failures (urgency=7: {urg7_cnt}, invalid category: {bad_cat_cnt})"
    )
    print(f"Rate limits recovered: {stats['rate_limits']}")
    print(f"Among {len(valid_recs)} valid records: wants_refund=True: {wants_refund_cnt}, null subscriber_id: {null_sid_cnt}")


def chunk_text(text: str, size: int = 400, overlap: int = 60):
    chunks = []
    step = size - overlap
    for start in range(0, len(text), step):
        chunks.append(text[start:start + size])
        if start + overlap >= len(text):
            break
    return chunks


def build_policy_collection(size: int = 400, overlap: int = 60, name: str = "policies_400"):
    client = chromadb.Client()
    try:
        client.delete_collection(name)
    except Exception:
        pass
    ef = SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
    col = client.create_collection(name=name, embedding_function=ef, metadata={"hnsw:space": "cosine"})

    ids, docs, metas = [], [], []
    for path in sorted(glob.glob(os.path.join(POL_DIR, "*.txt"))):
        fname = os.path.basename(path)
        with open(path, "r") as f:
            txt = f.read().strip()
        for idx, ch in enumerate(chunk_text(txt, size=size, overlap=overlap)):
            ids.append(f"{fname}::chunk_{idx}")
            docs.append(ch)
            metas.append({"source": fname, "chunk": idx})

    col.add(ids=ids, documents=docs, metadatas=metas)
    return col


def retrieve(col, query: str, k: int = 3):
    res = col.query(query_texts=[query], n_results=k, include=["documents", "metadatas", "distances"])
    out = []
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        sim = 1.0 - float(dist)
        out.append((meta["source"], sim, doc))
    return out


def run_rag():
    print("\n=== Task 4: Retrieval-Augmented Policy Assistant ===")
    col = build_policy_collection(size=400, overlap=60, name="policies_400")
    print(f"Total chunks (size=400, overlap=60): {col.count()}")

    eval_df = pd.read_csv(os.path.join(RAW_DIR, "policy_eval.csv")).fillna("")
    ans_df = eval_df[eval_df["expected_file"] != ""].copy()

    policy_texts = {}
    for p in sorted(glob.glob(os.path.join(POL_DIR, "*.txt"))):
        with open(p) as f:
            policy_texts[os.path.basename(p)] = f.read()

    def kw_baseline(q):
        q_words = set(re.findall(r"[a-z]+", q.lower())) - mock_llm.STOP
        best_f, best_ov = None, -1
        for fname in sorted(policy_texts):
            f_words = set(re.findall(r"[a-z]+", policy_texts[fname].lower())) - mock_llm.STOP
            ov = len(q_words & f_words)
            if ov > best_ov:
                best_ov, best_f = ov, fname
        return best_f

    top1_hits, top3_hits, ans_sims, unans_sims, kw_hits = [], [], [], [], []
    eval_rows = []

    for _, row in eval_df.iterrows():
        q, exp_f, exp_fact = row["question"], row["expected_file"], row["expected_fact"]
        hits = retrieve(col, q, k=3)
        sources = [h[0] for h in hits]
        top1_src, top1_sim = hits[0][0], hits[0][1]

        if exp_f:
            top1_hits.append(int(top1_src == exp_f))
            top3_hits.append(int(exp_f in sources))
            ans_sims.append(top1_sim)
            kw_hits.append(int(kw_baseline(q) == exp_f))
        else:
            unans_sims.append((q, top1_sim))

        eval_rows.append({
            "question": q,
            "expected_file": exp_f,
            "top1_source": top1_src,
            "top1_similarity": round(top1_sim, 4),
            "hit_at_3": int(exp_f in sources) if exp_f else "",
            "hits": hits,
            "expected_fact": exp_fact,
        })

    print(f"Answerable (12) -> top-3 hit: {sum(top3_hits)}/12 | top-1 hit: {sum(top1_hits)}/12 | keyword top-1: {sum(kw_hits)}/12")
    print(f"Answerable top-1 similarity: min={min(ans_sims):.3f}, max={max(ans_sims):.3f}, mean={np.mean(ans_sims):.3f}")
    print(f"Unanswerable top-1 similarities: {[round(s, 3) for _, s in unans_sims]}")

    thresh = round((min(ans_sims) + max(s for _, s in unans_sims)) / 2.0, 2)
    print(f"Chosen rejection threshold: {thresh:.2f} (margin = {min(ans_sims) - max(s for _, s in unans_sims):.3f})")

    def answer(question: str, grounded: bool = True):
        hits = retrieve(col, question, k=3)
        if grounded and hits[0][1] < thresh:
            return "I don't have enough information to answer that.", []
        ctx_blocks = "\n\n".join(f"[{src}]\n{doc}" for src, _, doc in hits)
        if grounded:
            sys_msg = (
                "POLICY ASSISTANT. Answer the question using only the context below. "
                "If the context does not contain the answer, say you do not have enough information."
            )
            usr_msg = f"CONTEXT:\n{ctx_blocks}\n\nQUESTION:\n{question}"
        else:
            sys_msg = "POLICY ASSISTANT. Answer the customer's policy question clearly."
            usr_msg = question
        ans = llm_client.call_llm([{"role": "system", "content": sys_msg}, {"role": "user", "content": usr_msg}])
        return ans, [h[0] for h in hits]

    mock_llm.reset()
    csv_out = []
    grounded_fact_hits, unans_fallbacks = 0, 0
    for r in eval_rows:
        g_ans, _ = answer(r["question"], grounded=True)
        u_ans, _ = answer(r["question"], grounded=False)
        if r["expected_file"]:
            if r["expected_fact"].lower() in g_ans.lower():
                grounded_fact_hits += 1
        else:
            if g_ans == "I don't have enough information to answer that.":
                unans_fallbacks += 1
        csv_out.append({
            "question": r["question"],
            "expected_file": r["expected_file"],
            "top1_source": r["top1_source"],
            "top1_similarity": r["top1_similarity"],
            "hit_at_3": r["hit_at_3"],
            "grounded_answer": g_ans,
            "ungrounded_answer": u_ans,
        })

    pd.DataFrame(csv_out).to_csv(os.path.join(OUT_DIR, "rag_eval.csv"), index=False)
    print(f"Grounded evaluation -> Answerable facts found: {grounded_fact_hits}/12 | Unanswerable fallbacks: {unans_fallbacks}/4")

    col_200 = build_policy_collection(size=200, overlap=30, name="policies_200")
    c200_top3_facts, c200_grounded_facts = 0, 0
    mock_llm.reset()
    for _, row in ans_df.iterrows():
        q, fact = row["question"], row["expected_fact"].lower()
        hits = retrieve(col_200, q, k=3)
        if any(fact in h[2].lower() for h in hits):
            c200_top3_facts += 1
        ctx_blocks = "\n\n".join(f"[{src}]\n{doc}" for src, _, doc in hits)
        g_ans = llm_client.call_llm([
            {"role": "system", "content": "POLICY ASSISTANT. Answer using only the context below."},
            {"role": "user", "content": f"CONTEXT:\n{ctx_blocks}\n\nQUESTION:\n{q}"},
        ])
        if fact in g_ans.lower():
            c200_grounded_facts += 1
    print(f"Chunk size=200, overlap=30 -> chunks={col_200.count()}, fact in top-3: {c200_top3_facts}/12, grounded answers with fact: {c200_grounded_facts}/12")


if __name__ == "__main__":
    run_client_demos()
    run_classification()
    run_extraction()
    run_rag()

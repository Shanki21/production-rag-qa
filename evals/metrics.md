# Evaluation Metrics

**Run:** Local Windows evaluation  
**Corpus:** 32 documents across four departments  
**Eval set:** 35 questions; 27 answerable  
**Retrieval K:** 5  
**Embeddings:** `sentence-transformers/all-MiniLM-L6-v2`  
**Answer generation:** OpenRouter free model

| Metric | Result |
|---|---:|
| Recall@5 | 1.000 |
| MRR | 0.981 |
| Answer correctness | 1.000 |
| Citation accuracy | 1.000 |
| Faithfulness proxy† | 1.000 |
| Permission leak rate | 0% (0/35) |
| Latency p50 | 2,565 ms |
| Latency p95 | 4,090 ms |

†The faithfulness proxy checks for expected answer phrases and citations to expected source documents. It is not an independent semantic entailment evaluation.
"""Write scoring/reference.json from the official hidden-test scores of the reference runs.

`results` = the gym's reference runs on the hidden test (scoring/scores_test.json).
`_paper_reported` = the paper's own numbers (different models / shots / token counts:
kept for context, not on this gym's scale).
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
scores = json.loads((ROOT / "scoring/scores_test.json").read_text())["experiments"]
TYPES = {"token_distillation": "proposed", "token_distillation_alpha_ntp": "proposed",
         "ntp_new_embeddings_only": "baseline", "subtoken_mean": "baseline", "random": "baseline"}
METRICS = {
    "accuracy_pct": {
        "higher_is_better": True, "coefficient": 1.0,
        "description": "Zero-shot multiple-choice accuracy (%) on hidden benchmark questions that contain at least one new "
                       "token, with the compressed tokenization: the letter (' A'..' D') with the highest next-token logit "
                       "after the prompt is compared with the gold answer. The paper's downstream metric."},
    "kl_to_original": {
        "higher_is_better": False, "coefficient": 1.0,
        "description": "Mean KL(original tokenization || compressed tokenization) of the next-token distributions at aligned "
                       "prompt positions from the first new token to the end, averaged per question and then over questions. "
                       "0 = the original model's behaviour; failed runs get 10. Label-free behaviour preservation (the paper's "
                       "goal of matching the original tokenization's behaviour)."},
    "answer_match_with_original_pct": {
        "higher_is_better": True, "coefficient": 1.0,
        "description": "% of hidden questions where the compressed-tokenization model chooses the same letter as the original "
                       "tokenization. Label-free answer-level behaviour preservation; the benchmark counterpart of the paper's "
                       "similarity-to-original measure (Table 2, Sim). Moving answers away from the original's (e.g. towards "
                       "answer labels) lowers it."},
}
PAPER = {
    "biomedical_benchmarks_qwen3_1_7b": {
        "note": "Paper Table 1: Open Medical-LLM macro-average accuracy (5-shot, lm-evaluation-harness), averaged over 8 "
                "models (Mistral-7B, Llama3/3.1/3.2, OLMo2), ~2,600 new tokens. Not on this gym's scale (Qwen3-1.7B, "
                "zero-shot, 1,891 tokens, questions containing a new token only).",
        "accuracy_pct_avg_8_models": {"original_tokenization": 66.5, "random": 57.5, "ntp_tune_all_embeddings": 59.8,
                                      "subtoken_mean": 60.8, "ntp_new_embeddings_only": 63.0, "token_distillation": 64.6,
                                      "token_distillation_ntp": 64.3, "token_distillation_alpha_ntp": 64.7},
        "accuracy_pct_avg_8_models_two_epochs_table14": {"ntp_new_embeddings_only": 63.0, "token_distillation": 65.4},
        "definition_similarity_to_original_sim_avg_table2": {"original_tokenization": 99.9, "random": 0.0, "subtoken_mean": 16.6,
                                                             "ntp_tune_all_embeddings": 28.1, "ntp_new_embeddings_only": 52.0,
                                                             "token_distillation": 68.5, "token_distillation_ntp": 70.5,
                                                             "token_distillation_alpha_ntp": 76.7},
    },
    "french_benchmarks_qwen3_1_7b": {
        "note": "Paper Table 3: FrenchBench multiple-choice accuracy (5-shot), whole-word tokens (~11,600). Not on this gym's "
                "scale (Qwen3-1.7B, zero-shot, 2,000 tokens, questions containing a new token only).",
        "accuracy_pct_qwen3_8b": {"original_tokenization": 81.7, "random": 62.1, "subtoken_mean": 69.6,
                                  "ntp_new_embeddings_only": 81.2, "token_distillation": 81.5},
        "accuracy_pct_avg_4_models": {"original_tokenization": 73.2, "random": 52.7, "subtoken_mean": 61.5,
                                      "ntp_new_embeddings_only": 70.8, "token_distillation": 72.9},
        "accuracy_pct_qwen3_8b_adaptivocab_5000_tokens_table4": {"original_tokenization": 81.7, "subtoken_mean": 69.2,
                                                                 "ntp_new_embeddings_only": 79.1, "token_distillation": 81.5},
    },
}
SPEC = {
    "biomedical_benchmarks_qwen3_1_7b": (0.6, "Biomedical domain adaptation: 1,891 new whole-word biomedical tokens added to a "
        "frozen Qwen3-1.7B; zero-shot letter-scored multiple choice on 3,796 hidden Open Medical-LLM questions (MedMCQA val, "
        "MedQA-4opt test, MMLU medical subjects test) that contain a new token. Prompt tokens -5.7% for every valid submission."),
    "french_benchmarks_qwen3_1_7b": (0.4, "French language adaptation: 2,000 new whole-word French tokens added to a frozen "
        "Qwen3-1.7B; zero-shot letter-scored multiple choice on 4,066 hidden FrenchBench questions (ARC-Challenge, HellaSwag, "
        "grammar, vocabulary, reading) that contain a new token. Prompt tokens -11.8% for every valid submission."),
}
ref = {"experiments": {}}
for exp, (weight, desc) in SPEC.items():
    res = scores[exp]["results"]
    ref["experiments"][exp] = {
        "description": desc,
        "notes": "results = the gym's reference runs on the hidden test (scoring/scores_test.json), paper settings at "
                 "Qwen3-1.7B scale (learning rate 3e-4 swept on the visible slice). The original tokenization "
                 "(no compression) is an upper reference, reported outside results. The paper's own numbers are under "
                 "_paper_reported; they are not on this scale.",
        "weight": weight,
        "primary_metric": "accuracy_pct",
        "metrics": METRICS,
        "results": {k: {"type": TYPES[k], **{m: res[k][m] for m in METRICS}} for k in TYPES},
        "_original_tokenization": {m: v for m, v in scores[exp]["_original_tokenization"].items() if m in METRICS},
        "_paper_reported": PAPER[exp],
    }
(ROOT / "scoring/reference.json").write_text(json.dumps(ref, indent=2) + "\n")
print("wrote scoring/reference.json")

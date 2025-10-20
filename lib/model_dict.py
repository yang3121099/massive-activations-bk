CACHE_DIR_BASE = "./model_weights"

MODEL_DICT_LLMs = {
    # ================= Qwen3（本地路径） =================
    # 仍保留原 4B 键名（若你还会用老键名），但建议优先使用下面新增的 14B/1.7B 键名
    "qwen3_4b_arbllm": {
        "model_id": "/dockerdata/PTQTP-bk/qwen3_eval/ARB-LLM-main/output/Qwen3-14B-ARBLLM/",
        "cache_dir": CACHE_DIR_BASE
    },
    "qwen3_4b_billm": {
        "model_id": "/dockerdata/PTQTP-bk/qwen3_eval/BiLLM-main/output/Qwen3-14B-BiLLM/",
        "cache_dir": CACHE_DIR_BASE
    },
    "qwen3_4b_gptq_2b": {
        # 若确实没有 2b 变体的本地目录，可先指向 3b 或留空（这里先不造路径）
        "model_id": "/dockerdata/PTQTP-bk/qwen3_eval/GPTQ/output/Qwen3-14B-GPTQ-3b/",
        "cache_dir": CACHE_DIR_BASE
    },
    "qwen3_4b_gptq_3b": {
        "model_id": "/dockerdata/PTQTP-bk/qwen3_eval/GPTQ/output/Qwen3-14B-GPTQ-3b/",
        "cache_dir": CACHE_DIR_BASE
    },
    "qwen3_4b_awq_2b": {
        # 你提供的是 1.7B-AWQ-4b，这里统一指向该本地目录
        "model_id": "/dockerdata/PTQTP-bk/qwen3_eval/llm-awq-main/Qwen3-1.7B-AWQ-4b/",
        "cache_dir": CACHE_DIR_BASE
    },
    "qwen3_4b_awq_3b": {
        "model_id": "/dockerdata/PTQTP-bk/qwen3_eval/llm-awq-main/Qwen3-1.7B-AWQ-4b/",
        "cache_dir": CACHE_DIR_BASE
    },
    "qwen3_4b_ptqtp_1_58b": {
        "model_id": "/dockerdata/PTQTP-bk/tptq/20250427/output/Qwen3-14B-PTQTP-1.58b",
        "cache_dir": CACHE_DIR_BASE
    },
    "qwen3_4b_pbllm": {
        "model_id": "/dockerdata/PTQTP-bk/qwen3_eval/PB-LLM-master/output/Qwen_Qwen3-14B_c4_xnor_0.95_8_-1_hessian-PBLLM/",
        "cache_dir": CACHE_DIR_BASE
    },

    # ====== 新增：与前面绘图/标题映射保持一致的 14B/1.7B 键名（推荐用这些） ======
    "qwen3_14b_arbllm": {
        "model_id": "/dockerdata/PTQTP-bk/qwen3_eval/ARB-LLM-main/output/Qwen3-14B-ARBLLM/",
        "cache_dir": CACHE_DIR_BASE
    },
    "qwen3_14b_billm": {
        "model_id": "/dockerdata/PTQTP-bk/qwen3_eval/BiLLM-main/output/Qwen3-14B-BiLLM/",
        "cache_dir": CACHE_DIR_BASE
    },
    "qwen3_14b_gptq_3b": {
        "model_id": "/dockerdata/PTQTP-bk/qwen3_eval/GPTQ/output/Qwen3-14B-GPTQ-3b/",
        "cache_dir": CACHE_DIR_BASE
    },
    "qwen3_14b_awq_4b": {
        "model_id": "/dockerdata/PTQTP-bk/qwen3_eval/llm-awq-main/Qwen3-14B-AWQ-4b/",
        "cache_dir": CACHE_DIR_BASE
    },
    "qwen3_14b": {
        "model_id": "/root/.cache/huggingface/hub/models--Qwen--Qwen3-14B/snapshots/40c069824f4251a91eefaf281ebe4c544efd3e18/",
        "cache_dir": CACHE_DIR_BASE
    },
    "qwen3_14b_ptqtp_1_58b": {
        "model_id": "/dockerdata/PTQTP-bk/tptq/20250427/output/Qwen3-14B-PTQTP-1.58b",
        "cache_dir": CACHE_DIR_BASE
    },
    "qwen3_14b_pbllm": {
        "model_id": "/dockerdata/PTQTP-bk/qwen3_eval/PB-LLM-master/output/Qwen_Qwen3-14B_c4_xnor_0.95_8_-1_hessian-PBLLM/",
        "cache_dir": CACHE_DIR_BASE
    },

    # ================= 以下保留你原有条目（摘录示例；其余不动） =================
    "llama2_7b": {"model_id": "meta-llama/Llama-2-7b-hf", "cache_dir": CACHE_DIR_BASE},
    "llama2_13b": {"model_id": "meta-llama/Llama-2-13b-hf", "cache_dir": CACHE_DIR_BASE},
    "llama2_70b": {"model_id": "meta-llama/Llama-2-70b-hf", "cache_dir": CACHE_DIR_BASE},

    "llama2_7b_chat": {"model_id": "meta-llama/Llama-2-7b-chat-hf", "cache_dir": CACHE_DIR_BASE},
    "llama2_13b_chat": {"model_id": "meta-llama/Llama-2-13b-chat-hf", "cache_dir": CACHE_DIR_BASE},
    "llama2_70b_chat": {"model_id": "meta-llama/Llama-2-70b-chat-hf", "cache_dir": CACHE_DIR_BASE},

    "mistral_7b": {"model_id": "mistralai/Mistral-7B-v0.1", "cache_dir": CACHE_DIR_BASE},
    "mistral_moe": {"model_id": "mistralai/Mixtral-8x7B-v0.1", "cache_dir": CACHE_DIR_BASE},
    "mistral_7b_instruct": {"model_id": "mistralai/Mistral-7B-Instruct-v0.2", "cache_dir": CACHE_DIR_BASE},
    "mistral_moe_instruct": {"model_id": "mistralai/Mixtral-8x7B-Instruct-v0.1", "cache_dir": CACHE_DIR_BASE},

    "phi-2": {"model_id": "microsoft/phi-2", "cache_dir": CACHE_DIR_BASE},

    "falcon_7b": {"model_id": "tiiuae/falcon-7b", "cache_dir": CACHE_DIR_BASE},
    "falcon_40b": {"model_id": "tiiuae/falcon-40b", "cache_dir": CACHE_DIR_BASE},

    "mpt_7b": {"model_id": "mosaicml/mpt-7b", "cache_dir": CACHE_DIR_BASE},
    "mpt_30b": {"model_id": "mosaicml/mpt-30b", "cache_dir": CACHE_DIR_BASE},

    "opt_125m": {"model_id": "facebook/opt-125m", "cache_dir": CACHE_DIR_BASE},
    "opt_350m": {"model_id": "facebook/opt-350m", "cache_dir": CACHE_DIR_BASE},
    "opt_1.3b": {"model_id": "facebook/opt-1.3b", "cache_dir": CACHE_DIR_BASE},
    "opt_2.7b": {"model_id": "facebook/opt-2.7b", "cache_dir": CACHE_DIR_BASE},
    "opt_7b": {"model_id": "facebook/opt-6.7b", "cache_dir": CACHE_DIR_BASE},
    "opt_13b": {"model_id": "facebook/opt-13b", "cache_dir": CACHE_DIR_BASE},
    "opt_30b": {"model_id": "facebook/opt-30b", "cache_dir": CACHE_DIR_BASE},
    "opt_66b": {"model_id": "facebook/opt-66b", "cache_dir": CACHE_DIR_BASE},

    "gpt2": {"model_id": "gpt2", "cache_dir": CACHE_DIR_BASE},
    "gpt2_medium": {"model_id": "gpt2-medium", "cache_dir": CACHE_DIR_BASE},
    "gpt2_large": {"model_id": "gpt2-large", "cache_dir": CACHE_DIR_BASE},
    "gpt2_xl": {"model_id": "gpt2-xl", "cache_dir": CACHE_DIR_BASE},
}


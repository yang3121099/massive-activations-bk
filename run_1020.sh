#!/bin/bash

# 使用8张GPU并行运行不同模型
#CUDA_VISIBLE_DEVICES=0 python main_llm.py \
#  --model "/dockerdata/PTQTP-bk/qwen3_eval/ARB-LLM-main/output/Qwen3-14B-ARBLLM/" \
#  --exp2 --savedir results/llm/layerwise/qwen3_14b_arbllm &

#CUDA_VISIBLE_DEVICES=1 python main_llm.py \
#  --model "/dockerdata/PTQTP-bk/qwen3_eval/BiLLM-main/output/Qwen3-14B-BiLLM/" \
#  --exp2 --savedir results/llm/layerwise/qwen3_14b_billm &

#CUDA_VISIBLE_DEVICES=2 python main_llm.py \
#  --model "/dockerdata/PTQTP-bk/qwen3_eval/GPTQ/output/Qwen3-14B-GPTQ-3b/" \
#  --exp2 --savedir results/llm/layerwise/qwen3_14b_gptq_3b &


# 替换原来的 AWQ 行
#CUDA_VISIBLE_DEVICES=3 python main_llm.py --model qwen3_14b_awq_4b --exp2 --savedir results/llm/layerwise/qwen3_14b_awq_4b &

# 新增官方原始模型 Qwen3-14B
CUDA_VISIBLE_DEVICES=6 python main_llm.py --model qwen3_14b --exp2 --savedir results/llm/layerwise/qwen3_14b &


CUDA_VISIBLE_DEVICES=4 python main_llm.py \
  --model "/dockerdata/PTQTP-bk/tptq/20250427/output/Qwen3-14B-PTQTP-1.58b" \
  --exp2 --savedir results/llm/layerwise/qwen3_14b_ptqtp_1_58b &

#CUDA_VISIBLE_DEVICES=5 python main_llm.py \
#  --model "/dockerdata/PTQTP-bk/qwen3_eval/PB-LLM-master/output/Qwen_Qwen3-14B_c4_xnor_0.95_8_-1_hessian-PBLLM/" \
#  --exp2 --savedir results/llm/layerwise/qwen3_14b_pbllm &

# 如需补足8卡，可重复任务或新增模型路径
# CUDA_VISIBLE_DEVICES=6 python main_llm.py ...
# CUDA_VISIBLE_DEVICES=7 python main_llm.py ...

# 等待所有进程完成
wait
echo "✅ 所有模型已完成运行"


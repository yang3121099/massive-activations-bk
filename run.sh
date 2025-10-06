#!/bin/bash

# 直接用8张卡并行运行
#CUDA_VISIBLE_DEVICES=0 python main_llm.py --model qwen3_4b_arbllm --exp2 --savedir results/llm/layerwise/qwen3_4b_arbllm &
#CUDA_VISIBLE_DEVICES=1 python main_llm.py --model qwen3_4b_billm --exp2 --savedir results/llm/layerwise/qwen3_4b_billm &
#CUDA_VISIBLE_DEVICES=2 python main_llm.py --model qwen3_4b_gptq_2b --exp2 --savedir results/llm/layerwise/qwen3_4b_gptq_2b &
#CUDA_VISIBLE_DEVICES=3 python main_llm.py --model qwen3_4b_gptq_3b --exp2 --savedir results/llm/layerwise/qwen3_4b_gptq_3b &
#CUDA_VISIBLE_DEVICES=4 python main_llm.py --model qwen3_4b_awq_2b --exp2 --savedir results/llm/layerwise/qwen3_4b_awq_2b &
#CUDA_VISIBLE_DEVICES=5 python main_llm.py --model qwen3_4b_awq_3b --exp2 --savedir results/llm/layerwise/qwen3_4b_awq_3b &
#CUDA_VISIBLE_DEVICES=6 python main_llm.py --model qwen3_4b_ptqtp_1_58b --exp2 --savedir results/llm/layerwise/qwen3_4b_ptqtp_1_58b &
#CUDA_VISIBLE_DEVICES=7 python main_llm.py --model qwen3_4b_pbllm --exp2 --savedir results/llm/layerwise/qwen3_4b_pbllm &

python main_llm.py --model qwen3_4b_instruct --exp2 --savedir results/llm/layerwise/qwen3_4b_instrcut
# 等待全部进程完成
wait
echo "✅ 所有模型已完成运行"


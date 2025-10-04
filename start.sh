#!/bin/bash
set -euo pipefail

# ========== 1) 配置 HF Token ==========
# 用法 1：在外部先导出 HUGGINGFACE_TOKEN 环境变量

# 导出供 transformers 使用（两种常见名字都设上，二选一也行）
export HUGGING_FACE_HUB_TOKEN="$HUGGINGFACE_TOKEN"
export HF_TOKEN="$HUGGINGFACE_TOKEN"

# ========== 2) 禁用/覆盖镜像，强制走官方域名 ==========
# 很多 401 就是因为镜像不支持带鉴权；直接改回官方。
unset HF_ENDPOINT
unset HUGGINGFACE_HUB_ENDPOINT
export HF_ENDPOINT="https://huggingface.co"

# （可选优化）启用大文件传输加速
export HF_HUB_ENABLE_HF_TRANSFER=1

# ========== 3) 目录准备 ==========
mkdir -p logs results/llm/layerwise

# ========== 4) 并行启动（8 卡） ==========
declare -A MODELS=(
  [0]="qwen3_4b_arbllm"
  [1]="qwen3_4b_billm"
  [2]="qwen3_4b_gptq_2b"
  [3]="qwen3_4b_gptq_3b"
  [4]="qwen3_4b_awq_2b"
  [5]="qwen3_4b_awq_3b"
  [6]="qwen3_4b_ptqtp_1_58b"
  [7]="qwen3_4b_pbllm"
)

pids=()
tags=()

for gpu in "${!MODELS[@]}"; do
  model="${MODELS[$gpu]}"
  echo "[LAUNCH] GPU $gpu -> $model"

  # 关键：把 token 显式传给 main_llm.py（你的 main_llm.py 会读 args.access_token）
  CUDA_VISIBLE_DEVICES=$gpu \
  python main_llm.py \
    --model "$model" \
    --exp2 \
    --access_token "$HUGGINGFACE_TOKEN" \
    --savedir "results/llm/layerwise/$model" \
    > "logs/$model.log" 2>&1 &

  pids+=($!)
  tags+=("$gpu:$model")
done

echo "等待所有进程结束..."
fail=0
for i in "${!pids[@]}"; do
  if wait "${pids[$i]}"; then
    echo "[OK]   ${tags[$i]}"
  else
    echo "[FAIL] ${tags[$i]}  (查看 logs/${tags[$i]#*:}.log)"
    fail=1
  fi
done

if [[ $fail -eq 0 ]]; then
  echo "✅ 所有模型成功完成"
else
  echo "❌ 有任务失败；请先检查 401/403/404、磁盘/显存不足等。"
  exit 1
fi

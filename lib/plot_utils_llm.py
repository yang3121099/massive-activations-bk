# -*- coding: utf-8 -*-
"""
可视化工具：
- 兼容 model_name 传入“键名”或“本地路径”
- 自动生成友好标题（Qwen3 变体等）
- 保存文件时使用安全文件名（去除斜杠/空格等）
"""

import os
import re

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

# ----------------------------
# Matplotlib 全局样式
# ----------------------------
matplotlib.rcParams['pgf.texsystem'] = 'pdflatex'
matplotlib.rcParams.update({
    'font.size': 18,
    'axes.labelsize': 20,
    'axes.titlesize': 24,
    'figure.titlesize': 28
})
matplotlib.rcParams['text.usetex'] = False

# ----------------------------
# 已知模型键名 -> 友好标题
# ----------------------------
MODEL_TITLE_DICT = {
    # LLaMA / Mistral / Falcon / Phi / OPT / MPT / Pythia / GPT2
    "llama2_7b": "LLaMA-2-7B", "mistral_7b": "Mistral-7B",
    "llama2_13b_chat": "LLaMA-2-13B-chat", "llama2_70b_chat": "LLaMA-2-70B-chat",
    "llama2_7b_chat": "LLaMA-2-7B-chat", "llama2_13b": "LLaMA-2-13B", "llama2_70b": "LLaMA-2-70B",
    "mistral_moe": "Mixtral-8x7B", "falcon_7b": "Falcon-7B", "falcon_40b": "Falcon-40B", "phi-2": "Phi-2",
    "opt_7b": "OPT-7B", "opt_13b": "OPT-13B", "opt_30b": "OPT-30B", "opt_66b": "OPT-66B",
    "mpt_7b": "MPT-7B", "mpt_30b": "MPT-30B", "pythia_7b": "Pythia-7B", "pythia_12b": "Pythia-12B",
    "gpt2": "GPT-2", "gpt2_large": "GPT-2-Large", "gpt2_xl": "GPT-2-XL", "gpt2_medium": "GPT-2-Medium",
    "mistral_moe_instruct": "Mixtral-8x7B-Instruct", "mistral_7b_instruct": "Mistral-7B-Instruct",

    # --- Qwen3 4B 系列（历史键名，保留兼容） ---
    "qwen3_4b_arbllm": "Qwen3-4B-ARBLLM",
    "qwen3_4b_billm": "Qwen3-4B-BiLLM",
    "qwen3_4b_gptq_2b": "Qwen3-4B-GPTQ-2b",
    "qwen3_4b_gptq_3b": "Qwen3-4B-GPTQ-3b",
    "qwen3_4b_awq_2b": "Qwen3-4B-AWQ-2b",
    "qwen3_4b_awq_3b": "Qwen3-4B-AWQ-3b",
    "qwen3_4b_ptqtp_1_58b": "Qwen3-4B-PTQTP-1.58b",
    "qwen3_4b_pbllm": "Qwen3-4B-PBLLM",

    # --- Qwen3 14B / 1.7B（推荐使用的键名） ---
    "qwen3_14b_arbllm": "Qwen3-14B-ARBLLM",
    "qwen3_14b_billm": "Qwen3-14B-BiLLM",
    "qwen3_14b_gptq_3b": "Qwen3-14B-GPTQ-3b",
    "qwen3_14b_awq_4b": "Qwen3-14B-AWQ-4b",
    "qwen3_14b_ptqtp_1_58b": "Qwen3-14B-PTQTP-1.58b",
    "qwen3_14b_pbllm": "Qwen3-14B-PBLLM",
    "qwen3_14b": "Qwen3-14B",
    "qwen3_17b_awq_4b": "Qwen3-1.7B-AWQ-4b",
    "qwen3_17b": "Qwen3-1.7B",
}

# ----------------------------
# 工具函数：路径/标题/文件名兼容
# ----------------------------

def _basename(path_or_name: str) -> str:
    """拿到末级名：若传路径则取 basename，否则原样返回。"""
    s = path_or_name.replace("\\", "/")
    if "/" in s:
        s = s.rstrip("/")
        s = s.split("/")[-1]
    return s

def _safe_tag(name: str) -> str:
    """名称 -> 安全的文件名片段（仅保留字母数字、点、下划线、连字符）。"""
    name = _basename(name)
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name)

def _guess_title_from_basename(bn: str) -> str:
    """根据常见模式从 basename 猜一个友好标题。"""
    lower = bn.lower()
    if "arbllm" in lower:
        if "14b" in lower:
            return "Qwen3-14B-ARBLLM"
        if "4b" in lower:
            return "Qwen3-4B-ARBLLM"
        return "Qwen3-ARBLLM"
    if "billm" in lower:
        if "14b" in lower:
            return "Qwen3-14B-BiLLM"
        if "4b" in lower:
            return "Qwen3-4B-BiLLM"
        return "Qwen3-BiLLM"
    if "gptq" in lower:
        if "3b" in lower:
            return "Qwen3-14B-GPTQ-3b" if "14b" in lower else "Qwen3-GPTQ-3b"
        if "2b" in lower:
            return "Qwen3-4B-GPTQ-2b"
        return "Qwen3-GPTQ"
    if "awq" in lower:
        if "1.7b" in lower:
            return "Qwen3-1.7B-AWQ-4b" if "4b" in lower else "Qwen3-1.7B-AWQ"
        if "14b" in lower:
            return "Qwen3-14B-AWQ-4b" if "4b" in lower else "Qwen3-14B-AWQ"
        if "4b" in lower:
            return "Qwen3-4B-AWQ-4b"
        return "Qwen3-AWQ"
    if "ptqtp" in lower:
        m = re.search(r"ptqtp[-_]?(\d+(?:\.\d+)?b)", lower, flags=re.I)
        ver = m.group(1) if m else None
        if "14b" in lower and ver:
            return f"Qwen3-14B-PTQTP-{ver}"
        return "Qwen3-PTQTP" if not ver else f"Qwen3-PTQTP-{ver}"
    if "pbllm" in lower:
        return "Qwen3-14B-PBLLM" if "14b" in lower else "Qwen3-PBLLM"

    # 回退：把下划线/多空白美化为连字符
    return re.sub(r"[_\s]+", "-", _basename(bn))

def _normalize_model_name(model_name: str) -> str:
    """
    将传入的 model_name 统一成一个“键式名字”：
    - 如果是键：原样返回；
    - 如果是路径：返回 basename（去掉路径）。
    """
    if isinstance(model_name, str) and ("/" in model_name or "\\" in model_name):
        return _basename(model_name)
    return model_name

def _get_title(model_name: str) -> str:
    """安全获取标题；若没有映射，尝试从 basename 推断；最终回退为 basename 原文。"""
    key = _normalize_model_name(model_name)
    if key in MODEL_TITLE_DICT:
        return MODEL_TITLE_DICT[key]
    return _guess_title_from_basename(key)

# ----------------------------
# 具体绘图函数
# ----------------------------

def plot_3d_feat_sub(ax, obj, seq_id, layer_id, model_name):
    """
    3D 特征子图：
    - obj[f"{layer_id}"] -> Tensor，形状与现有逻辑保持一致
    - obj["seq"] -> token 序列（列表）
    """
    num_tokens = len(obj["seq"])
    num_channels = obj[f"{layer_id}"].shape[2]
    inp_seq = obj["seq"]
    inp_seq = [x if x != "<0x0A>" else r"\n" for x in inp_seq]

    xdata = np.array([np.linspace(0, num_tokens - 1, num_tokens) for _ in range(num_channels)])
    ydata = np.array([np.ones(num_tokens) * i for i in range(num_channels)])
    zdata = obj[f"{layer_id}"][0].abs().numpy().T

    ax.plot_wireframe(xdata, ydata, zdata, rstride=0, color="royalblue", linewidth=2.5)

    ax.set_xticks(np.linspace(0, num_tokens - 1, num_tokens), inp_seq, rotation=50, fontsize=16)
    ax.set_zticks([0, 1000, 2000], ["0", "1k", "2k"], fontsize=15)
    ax.set_yticks([1415, 2533], [1415, 2533], fontsize=15, fontweight="heavy")

    if len(ax.get_xticklabels()) > 0:
        ax.get_xticklabels()[0].set_weight("heavy")
    if seq_id in [0, 1] and len(ax.get_xticklabels()) > 3:
        ax.get_xticklabels()[3].set_weight("heavy")

    ax.set_title(_get_title(model_name), fontsize=18, fontweight="bold", y=1.015)

    plt.setp(ax.get_xticklabels(), rotation=50, ha="right", va="center", rotation_mode="anchor")
    plt.setp(ax.get_yticklabels(), ha="left", rotation_mode="anchor")

    ax.tick_params(axis='x', which='major', pad=-4)
    ax.tick_params(axis='y', which='major', pad=-5)
    ax.tick_params(axis='z', which='major', pad=-1)
    ax.set_zlim(0, 2400)

def plot_3d_feat(obj, layer_id, model_name, savedir):
    """
    绘制 3D 特征（单子图），并保存 PNG：
    文件名示例：Qwen3-14B-ARBLLM_layer_12.png
    """
    fig = plt.figure(figsize=(14, 6))
    fig.tight_layout()
    plt.subplots_adjust(wspace=0.13)

    ax = fig.add_subplot(1, 1, 1, projection='3d')
    plot_3d_feat_sub(ax, obj, 0, layer_id, model_name)

    tag = _safe_tag(_normalize_model_name(model_name))
    os.makedirs(savedir, exist_ok=True)
    plt.savefig(os.path.join(savedir, f"{tag}_layer_{layer_id+1}.png"),
                bbox_inches="tight", dpi=200)
    plt.close(fig)

def plot_layer_ax_sub(ax, mean, model_name):
    """
    每层统计量折线子图：
    - mean: 形如 [top1, top2, top3, median] x num_layers
    """
    colors = ["cornflowerblue", "mediumseagreen", "C4", "teal", "dimgrey"]
    x_axis = np.arange(mean.shape[-1]) + 1

    for i in range(3):
        ax.plot(x_axis, mean[i], label=f"Top {i+1}",
                color=colors[i], linestyle="-",
                marker="o", markerfacecolor='none', markersize=5)

    ax.plot(x_axis, mean[-1], label="Median",
            color=colors[-1], linestyle="-",
            marker="v", markerfacecolor='none', markersize=5)

    ax.set_title(_get_title(model_name), fontsize=18, fontweight="bold")

    num_layers = mean.shape[1]
    xtick_label = [1, num_layers // 4, num_layers // 2, num_layers * 3 // 4, num_layers]
    ax.set_xticks(xtick_label, xtick_label, fontsize=16)

    ax.set_xlabel('Layers', fontsize=18, labelpad=0.8)
    ax.set_ylabel("Magnitudes", fontsize=18)
    ax.tick_params(axis='x', which='major', pad=1.0)
    ax.tick_params(axis='y', which='major', pad=0.4)
    ax.grid(axis='x', color='0.75')

def plot_layer_ax(obj, model_name, savedir):
    """
    绘制层级统计折线图，并保存 PNG：
    文件名示例：Qwen3-14B-ARBLLM.png
    """
    fig, axs = plt.subplots(nrows=1, ncols=1, figsize=(7.5, 4.5))
    fig.tight_layout()
    plt.subplots_adjust(wspace=0.13)

    mean = np.mean(obj, axis=0)  # 形状符合你原始数据结构
    plot_layer_ax_sub(axs, mean, model_name)

    leg = axs.legend(loc='center', bbox_to_anchor=(0.5, -0.25),
                     ncol=4, fancybox=True, prop={'size': 14})
    leg.get_frame().set_edgecolor('silver')
    leg.get_frame().set_linewidth(1.0)

    tag = _safe_tag(_normalize_model_name(model_name))
    os.makedirs(savedir, exist_ok=True)
    plt.savefig(os.path.join(savedir, f"{tag}.png"), bbox_inches="tight", dpi=200)
    plt.close(fig)

def plot_attn_sub(ax, corr, model_name, layer_id):
    """
    注意力相关热力图子图（下三角掩码）。
    - corr: 2D numpy.array，已做平均与类型转换
    """
    mask = np.zeros_like(corr)
    mask[np.triu_indices_from(mask, k=1)] = True

    sns.heatmap(corr, mask=mask, square=True, ax=ax,
                cmap="YlGnBu",
                cbar_kws={"shrink": 1.0, "pad": 0.01, "aspect": 50})

    ax.set_facecolor("whitesmoke")
    cax = ax.figure.axes[-1]
    cax.tick_params(labelsize=18)

    ax.set(xticklabels=[])
    ax.set(yticklabels=[])
    ax.tick_params(left=False, bottom=False)

    ax.set_title(f"{_get_title(model_name)}, Layer {layer_id+1}",
                 fontsize=24, fontweight="bold")

def plot_attn(attn_logits, model_name, layer_id, savedir):
    """
    绘制注意力相关热力图，并保存 PDF：
    文件名示例：Qwen3-14B-ARBLLM_layer12.pdf
    """
    fig, axs = plt.subplots(nrows=1, ncols=1, figsize=(8, 4.75))
    fig.tight_layout()
    plt.subplots_adjust(wspace=0.15)

    corr = attn_logits.numpy()[0].mean(0).astype("float64")
    plot_attn_sub(axs, corr, model_name, layer_id)

    tag = _safe_tag(_normalize_model_name(model_name))
    os.makedirs(savedir, exist_ok=True)
    plt.savefig(os.path.join(savedir, f"{tag}_layer{layer_id+1}.pdf"),
                bbox_inches="tight", dpi=200)
    plt.close(fig)


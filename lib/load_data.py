import os
import random
import numpy as np
import torch
from datasets import load_dataset


def set_seed(seed: int):
    np.random.seed(seed)
    torch.random.manual_seed(seed)
    random.seed(seed)


def _auto_device(device):
    if device is not None:
        return device
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _concat_and_chunk(text_list, tokenizer, nsamples=50, seqlen=2048, device=None):
    """
    将若干文本拼接后一次性分词，再按 seqlen 切成 nsamples 段。
    如果 token 不足，会尽量缩减样本数，以避免索引越界。
    """
    device = _auto_device(device)

    # 分词（不加特殊符号，避免对统计干扰）
    enc = tokenizer(
        "\n\n".join(text_list),
        return_tensors="pt",
        add_special_tokens=False,
        truncation=False,
    ).input_ids  # [1, T]
    T = enc.shape[1]
    max_nsamples = T // seqlen
    if max_nsamples == 0:
        # 不足一段，直接 pad/截断到 seqlen（保底）
        if T >= seqlen:
            enc = enc[:, :seqlen]
        else:
            pad = enc.new_full((1, seqlen - T), tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
            enc = torch.cat([enc, pad], dim=1)
        return [enc.to(device)]

    ns = min(nsamples, max_nsamples)
    out = []
    for i in range(ns):
        sl = i * seqlen
        sr = sl + seqlen
        out.append(enc[:, sl:sr].to(device))
    return out


def get_data(tokenizer, nsamples=50, seqlen=2048, device=None):
    """
    原来的 RedPajama 采样逻辑，改为 trust_remote_code=True 并增加稳健性。
    """
    # 允许运行数据集自定义代码，防止 ValueError
    valdata = load_dataset("togethercomputer/RedPajama-Data-1T-Sample", trust_remote_code=True)

    num_seq = len(valdata["train"])
    pick_n = min(500, num_seq)
    seq_indices = np.random.choice(num_seq, pick_n, replace=False).tolist()
    seq_list = [valdata["train"][i]["text"] for i in seq_indices]

    return _concat_and_chunk(seq_list, tokenizer, nsamples=nsamples, seqlen=seqlen, device=device)


def get_wikitext(tokenizer, seqlen=2048, device=None):
    testdata = load_dataset("wikitext", "wikitext-2-raw-v1", split="test", trust_remote_code=True)
    seq_list = testdata["text"]
    # 按原始实现：将整个 test 拼接后整体切片
    return _concat_and_chunk(seq_list, tokenizer, nsamples=len("".join(seq_list)) // max(1, seqlen), seqlen=seqlen, device=device)


def get_pg19(tokenizer, seqlen=2048, device=None):
    valdata = load_dataset("emozilla/pg19", split="validation", trust_remote_code=True)
    # 原实现是取前 5 段拼接，并切出 100 个片段；这里沿用但更健壮
    text = " ".join(valdata[:5]["text"])
    device = _auto_device(device)
    enc = tokenizer(text, return_tensors="pt", add_special_tokens=False, truncation=False).input_ids
    T = enc.shape[1]
    max_nsamples = max(1, T // seqlen)
    ns = min(100, max_nsamples)
    out = []
    for i in range(ns):
        sl = i * seqlen
        sr = sl + seqlen
        out.append(enc[:, sl:sr].to(device))
    # 若不足一段，至少返回一段（pad/截断）
    if not out:
        if T >= seqlen:
            enc = enc[:, :seqlen]
        else:
            pad = enc.new_full((1, seqlen - T), tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
            enc = torch.cat([enc, pad], dim=1)
        out = [enc.to(device)]
    return out


def get_c4(tokenizer, seqlen=2048, device=None):
    valdata = load_dataset("NeelNanda/c4-10k", trust_remote_code=True)
    # 原实现：取前 5000 段拼接，切 100 段
    text_list = valdata["train"][:5000]["text"]
    chunks = _concat_and_chunk(text_list, tokenizer, nsamples=100, seqlen=seqlen, device=device)
    return chunks


def get_test_data(dataset_name, tokenizer=None, seed=0, seqlen=2048, device=None):
    """
    与原接口保持一致，增加随机种子初始化和默认分发。
    """
    set_seed(seed)
    name = (dataset_name or "").lower()
    if name == "wikitext":
        return get_wikitext(tokenizer, seqlen=seqlen, device=device)
    elif name == "c4":
        return get_c4(tokenizer, seqlen=seqlen, device=device)
    elif name == "pg19":
        return get_pg19(tokenizer, seqlen=seqlen, device=device)
    else:
        # 默认回退到 RedPajama 的采样逻辑
        return get_data(tokenizer, nsamples=50, seqlen=seqlen, device=device)


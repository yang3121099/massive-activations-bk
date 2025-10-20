# lib/load_model.py
import os

import torch
import timm
from transformers import AutoTokenizer, AutoModelForCausalLM

from .model_dict import MODEL_DICT_LLMs


def _infer_layers_hidden_seq(model, model_key: str):
    """
    尝试以通用方式从不同架构中提取:
      - layers: 可迭代的 block 列表
      - hidden_size: 隐藏维度
      - seq_len: 最大上下文长度 (优先从 config 读取)
    """
    # 首先从 config 里拿最大位置长度（若不存在，后面再给缺省）
    seq_len = getattr(model.config, "max_position_embeddings", None)

    layers = None
    hidden_size = None

    # 尝试 1：LLaMA / Mistral / Phi-2 / Qwen 常见路径
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        layers = model.model.layers
        hidden_size = getattr(model.config, "hidden_size", None)

    # 尝试 2：Falcon / GPT-2 等
    if layers is None and hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        layers = model.transformer.h
        hidden_size = getattr(model.config, "hidden_size", None) or getattr(model.transformer, "embed_dim", None)

    # 尝试 3：GPT-NeoX / Pythia
    if layers is None and hasattr(model, "gpt_neox") and hasattr(model.gpt_neox, "layers"):
        layers = model.gpt_neox.layers
        hidden_size = getattr(model.gpt_neox.config, "hidden_size", None)

    # 尝试 4：OPT
    if layers is None and hasattr(model, "model") and hasattr(model.model, "decoder") and hasattr(model.model.decoder, "layers"):
        layers = model.model.decoder.layers
        hidden_size = getattr(model.config, "hidden_size", None)
        if seq_len is None:
            seq_len = 2048

    # 尝试 5：兜底（少数实现可能直接暴露 layers）
    if layers is None and hasattr(model, "layers"):
        layers = model.layers
        hidden_size = getattr(model.config, "hidden_size", None)

    # 最终校验
    if layers is None or hidden_size is None:
        raise RuntimeError(
            f"Cannot infer layers/hidden_size for model '{model_key}'. "
            f"Please extend the layer-parsing logic for this architecture. "
            f"(attrs preview: {dir(model)[:50]} ...)"
        )

    # 缺省的序列长度（根据常见架构给出保守默认）
    if seq_len is None:
        if "gpt2" in model_key:
            seq_len = 1024
        elif any(k in model_key for k in ["mpt", "opt", "pythia"]):
            seq_len = 2048
        else:
            seq_len = 4096

    return layers, hidden_size, seq_len


def load_llm(args):
    """
    支持两种用法：
    1) 传“键名” -> 在 MODEL_DICT_LLMs 中查找对应条目加载
    2) 传“本地目录路径” -> 直接从该路径加载（local_files_only=True）
    其他逻辑尽量与原版保持一致
    """
    print(f"loading model {args.model}")

    # 允许传字典键或本地目录路径
    entry = MODEL_DICT_LLMs.get(args.model)
    if entry is not None:
        model_id = entry["model_id"]
        cache_dir = entry.get("cache_dir", None)
        is_local = os.path.isdir(model_id)
    else:
        if os.path.isdir(args.model):
            model_id = args.model
            cache_dir = None
            is_local = True
        else:
            raise KeyError(
                f"Unknown model key '{args.model}'. "
                f"Either add it to MODEL_DICT_LLMs, or pass a valid local model directory."
            )

    # 用于规则判断的合并键
    joined_key = f"{args.model}|{model_id}".lower()

    # 诸多社区权重（qwen/llama/mistral 等）需要 trust_remote_code
    needs_trust = any(k in joined_key for k in [
        "falcon", "mpt", "phi", "qwen", "llama", "mixtral", "mistral", "opt", "gpt2"
    ])

    # 统一的 from_pretrained 参数
    common_kwargs = dict(
        torch_dtype=torch.float16,         # torch_dtype 的更现代写法
        cache_dir=cache_dir,
        low_cpu_mem_usage=True,
        device_map="auto",
        token=getattr(args, "access_token", None),
        local_files_only=True if is_local else False,
    )
    if needs_trust:
        common_kwargs["trust_remote_code"] = True

    # 个别架构可选 revision（保持你原逻辑）
    _rev = getattr(args, "revision", None)
    if ("mistral" in joined_key or "pythia" in joined_key) and _rev is not None:
        model = AutoModelForCausalLM.from_pretrained(model_id, revision=_rev, **common_kwargs)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_id, **common_kwargs)
    model.eval()

    # tokenizer：mpt/pythia 用 fast，其它保守用 slow
    use_fast = True if ("mpt" in joined_key or "pythia" in joined_key) else False
    tok_kwargs = dict(use_fast=use_fast, token=getattr(args, "access_token", None))
    if needs_trust:
        tok_kwargs["trust_remote_code"] = True
    if is_local:
        tok_kwargs["local_files_only"] = True
    tokenizer = AutoTokenizer.from_pretrained(model_id, **tok_kwargs)

    # 设备选择逻辑（保持你的特殊处理）
    device = torch.device("cuda:0")
    if "mpt_30b" in joined_key:
        # mpt_30b 的 embedding 设备
        device = model.hf_device_map["transformer.wte"]
    elif any(x in joined_key for x in ["30b", "65b", "70b", "40b"]):
        # 大模型用 lm_head 的设备
        device = torch.device("cuda:" + str(model.hf_device_map["lm_head"]))
    if "llama2_13b" == args.model:
        device = torch.device("cuda:1")

    # 统一推断层/隐藏维/上下文长度（用你文件里已有的辅助函数）
    layers, hidden_size, seq_len = _infer_layers_hidden_seq(model, str(args.model))

    return model, tokenizer, device, layers, hidden_size, seq_len


def load_vit(args):
    if args.model_family == "mae":
        patch_size = 14 if args.model_size == "huge" else 16
        model = timm.create_model(f'vit_{args.model_size}_patch{patch_size}_224.mae', pretrained=True)
    elif args.model_family == "openai_clip":
        patch_size = 14 if args.model_size == "large" else 16
        model = timm.create_model(f"vit_{args.model_size}_patch{patch_size}_clip_224.openai", pretrained=True)
    elif args.model_family == "dinov2":
        model = timm.create_model(f"vit_{args.model_size}_patch14_dinov2.lvd142m", pretrained=True, num_classes=1000)
    elif args.model_family == "dinov2_reg":
        model = timm.create_model(f"vit_{args.model_size}_patch14_reg4_dinov2.lvd142m", pretrained=True, num_classes=1000)
    else:
        raise ValueError(f"Unknown ViT family: {args.model_family}")

    model = model.cuda()
    model = model.eval()

    layers = model.blocks

    data_config = timm.data.resolve_model_data_config(model)
    val_transform = timm.data.create_transform(**data_config, is_training=False)

    return model, layers, val_transform


def load_dinov2_linear_head(args):
    assert "dinov2" in args.model_family, "this function is only for dinov2 models"
    if args.model_family == "dinov2_reg":
        linear_head_path = os.path.join(args.linear_head_path, f"dinov2_vit{args.model_size[0]}14_reg4_linear_head.pth")
    elif args.model_family == "dinov2":
        linear_head_path = os.path.join(args.linear_head_path, f"dinov2_vit{args.model_size[0]}14_linear_head.pth")
    else:
        raise ValueError(f"Unknown dinov2 family: {args.model_family}")

    linear_head_weights = torch.load(linear_head_path)
    return linear_head_weights


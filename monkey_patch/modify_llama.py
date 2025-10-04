# monkey_patch/modify_llama.py
import types
import torch

"""
提供两个入口：
 - enable_llama_custom_decoderlayer(layer, layer_id)
 - enable_llama_custom_attention(layer, layer_id)

功能：
1) 在 decoder layer 的 forward 返回后，记录 layer.feat = hidden_states.detach()
2) 在 self_attn.forward 返回后，尽力把注意力权重放到 layer.self_attn.attn_logits（若能拿到）
   - 不强行添加 output_attentions 之类的参数，以最大化兼容性
"""


def _unpack_attn_call_output(out):
    """
    统一解析注意力模块的返回，尽量得到:
      - hidden_states
      - attn_weights (可能为 None)
      - present_kv (可能为 None)
    允许的形态：
      - (hidden_states, attn_weights, present_kv)
      - (hidden_states, present_kv)        # 常见于部分实现
      - (hidden_states,) / hidden_states   # 仅返回隐藏状态
      - 其它：尽量兜底
    """
    hidden_states = None
    attn_weights = None
    present_kv = None

    if isinstance(out, tuple):
        if len(out) == 3:
            hidden_states, attn_weights, present_kv = out
        elif len(out) == 2:
            hidden_states, second = out
            # 如果 second 是 Tensor 且像注意力权重（通常 >=3 维），视为 attn_weights；否则当作 cache
            if torch.is_tensor(second) and second.dim() >= 3:
                attn_weights = second
                present_kv = None
            else:
                present_kv = second
                attn_weights = None
        elif len(out) >= 1:
            hidden_states = out[0]
            present_kv = out[1] if len(out) > 1 else None
            attn_weights = None
    else:
        # 非 tuple：直接当作 hidden_states
        hidden_states = out

    return hidden_states, attn_weights, present_kv


def _extract_hidden_from_layer_out(out):
    """decoder layer forward 的返回：多数实现第 0 项或本身就是 hidden_states。"""
    if isinstance(out, tuple):
        return out[0]
    return out


def _wrap_self_attn_forward(self_attn):
    """包裹自注意力 forward：不改变原有签名，尽力捕获注意力权重为 attn_logits。"""
    if hasattr(self_attn, "_orig_forward"):
        return self_attn  # 已包裹

    # 保存原始（绑定后）的 forward
    self_attn._orig_forward = self_attn.forward

    def wrapped_forward(self, *args, **kwargs):
        # 不强加额外 kwargs，最大兼容
        out = self._orig_forward(*args, **kwargs)

        hidden_states, attn_weights, present_kv = _unpack_attn_call_output(out)

        # 尝试保存注意力“权重/概率/对数值”为 attn_logits（命名保持与上游一致）
        try:
            self.attn_logits = attn_weights.detach().cpu() if attn_weights is not None else None
        except Exception:
            self.attn_logits = None

        # 返回与原实现尽量一致的结构
        return out

    self_attn.forward = types.MethodType(wrapped_forward, self_attn)
    return self_attn


def _wrap_decoderlayer_forward(layer):
    """包裹 decoder layer forward：记录 layer.feat 为整段 hidden_states。"""
    if hasattr(layer, "_orig_forward"):
        return layer  # 已包裹

    layer._orig_forward = layer.forward

    def llama_custom_decoderlayer_forward(self, *args, **kwargs):
        out = self._orig_forward(*args, **kwargs)
        hidden_states = _extract_hidden_from_layer_out(out)
        try:
            self.feat = hidden_states.detach()
        except Exception:
            self.feat = None
        return out

    layer.forward = types.MethodType(llama_custom_decoderlayer_forward, layer)
    return layer


def enable_llama_custom_decoderlayer(layer, layer_id: int):
    """
    - 捕获 layer.feat
    - 同时包裹 self_attn.forward（以便后面可能需要 attn_logits）
    """
    if hasattr(layer, "self_attn"):
        _wrap_self_attn_forward(layer.self_attn)
    _wrap_decoderlayer_forward(layer)


def enable_llama_custom_attention(layer, layer_id: int):
    """
    仅用于注意力可视化；若底层实现不返回权重，则 attn_logits=None。
    """
    if hasattr(layer, "self_attn"):
        _wrap_self_attn_forward(layer.self_attn)


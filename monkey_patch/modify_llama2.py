# monkey_patch/modify_llama.py
import types
import torch

"""
这个文件提供两个入口：
 - enable_llama_custom_decoderlayer(layer, layer_id)
 - enable_llama_custom_attention(layer, layer_id)

目标：
1) 捕获每一层经过后的特征，用于 exp1/exp2 中的统计：
   - 我们在 decoder layer 的 forward 返回 hidden_states 时，记录 layer.feat = hidden_states.detach()

2) 可选地在注意力层 forward 中捕获注意力权重（或 logits），用于 exp4 可视化：
   - 如果底层模型返回了 attention_probs/weights，我们存到 layer.self_attn.attn_logits（保持你原调用点一致）
   - 若底层实现没有返回权重，我们不报错，只是置 None

同时兼容两种注意力返回签名：
 - 3 元组: (hidden_states, attn_weights, present_kv)
 - 2 元组: (hidden_states, present_kv)
"""

# -------------------------
# 工具：尝试从各种返回中取 hidden_states / attn / present
# -------------------------
def _unpack_attn_call_output(out):
    """
    将注意力模块的返回统一解析为 (hidden_states, attn_weights, present_kv)
    允许:
      - (hidden_states, attn_weights, present_kv)
      - (hidden_states, present_kv)
      - 其它: 只返回 hidden_states，其余为 None
    """
    if isinstance(out, tuple):
        if len(out) == 3:
            hidden_states, attn_weights, present_kv = out
            return hidden_states, attn_weights, present_kv
        elif len(out) == 2:
            hidden_states, present_kv = out
            return hidden_states, None, present_kv
        elif len(out) >= 1:
            hidden_states = out[0]
            present_kv = out[1] if len(out) > 1 else None
            return hidden_states, None, present_kv
    # dict 或其它类型，尽量兜底
    try:
        hs = out[0]
    except Exception:
        hs = out
    return hs, None, None


def _extract_hidden_from_layer_out(out):
    """
    decoder layer forward 的返回，有的实现是 tuple，有的是单值。
    我们尽量拿第一个位置作为 hidden_states。
    """
    if isinstance(out, tuple):
        return out[0]
    return out


# -------------------------
# 注意力层包装：捕获 attn 权重（若可用）
# -------------------------
def _wrap_self_attn_forward(self_attn):
    if hasattr(self_attn, "_orig_forward"):
        # 避免重复包裹
        return self_attn

    self_attn._orig_forward = self_attn.forward

    def wrapped_forward(*args, **kwargs):
        # 尝试请求返回注意力（不同模型可能用不同开关；如果不支持，会被忽略）
        kwargs = dict(kwargs)
        kwargs.setdefault("output_attentions", True)

        out = self_attn._orig_forward(*args, **kwargs)
        hidden_states, attn_weights, present_kv = _unpack_attn_call_output(out)

        # 将注意力权重/概率/对数值存一份，便于 exp4 可视化逻辑读取
        # 命名保持为 attn_logits，以兼容调用方
        try:
            self_attn.attn_logits = attn_weights.detach().cpu() if attn_weights is not None else None
        except Exception:
            self_attn.attn_logits = None

        # 返回时保持与原实现相同的签名（尽量保持 3 元组/2 元组透明）
        if isinstance(out, tuple):
            return out
        return hidden_states

    self_attn.forward = types.MethodType(wrapped_forward, self_attn)
    return self_attn


# -------------------------
# DecoderLayer 包装：捕获 layer.feat
# -------------------------
def _wrap_decoderlayer_forward(layer):
    if hasattr(layer, "_orig_forward"):
        # 避免重复包裹
        return layer

    layer._orig_forward = layer.forward

    def llama_custom_decoderlayer_forward(self, *args, **kwargs):
        """
        通用 decoder layer forward 包装：
        - 调用原 forward
        - 从返回中拿到 hidden_states
        - 记录 self.feat = hidden_states.detach()
        - 返回原始结果
        """
        out = self._orig_forward(*args, **kwargs)
        hidden_states = _extract_hidden_from_layer_out(out)

        # 记录整段序列的最后一个位置的向量，还是全部序列？
        # 你的上游对 feat 会做 flatten & sort/median，因此保留完整 [B, T, C] 更通用。
        try:
            self.feat = hidden_states.detach()
        except Exception:
            # 兜底：尽量不破坏执行
            self.feat = None

        return out

    layer.forward = types.MethodType(llama_custom_decoderlayer_forward, layer)
    return layer


# -------------------------
# 对外入口
# -------------------------
def enable_llama_custom_decoderlayer(layer, layer_id: int):
    """
    在 decoder layer 级别挂钩，捕获 layer.feat。
    同时对 layer.self_attn 做轻度包装，以便后续 exp4 需要读取 attn_logits。
    """
    # 包装注意力（可选，若底层不支持输出注意力，将置 None）
    if hasattr(layer, "self_attn"):
        _wrap_self_attn_forward(layer.self_attn)

    # 包装 layer.forward，捕获特征
    _wrap_decoderlayer_forward(layer)


def enable_llama_custom_attention(layer, layer_id: int):
    """
    仅用于 exp4 的注意力可视化，在 attention forward 中捕获 attn_logits。
    """
    if hasattr(layer, "self_attn"):
        _wrap_self_attn_forward(layer.self_attn)
    else:
        # 没有 self_attn 属性的实现，直接忽略（上游会抛错时提示不支持）
        pass


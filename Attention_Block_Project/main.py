
# 整体流程：
#
#     文本
#      ↓  vocab 查表（OOV → <UNK>）
#     Token ID
#      ↓  按 batch 内最长句 padding
#     input_ids (B, T)  +  pad_mask (B, T)
#      ↓  nn.Embedding
#     x (B, T, d_model)
#      ↓  Linear(d → 3d) 再切分
#     Q, K, V (B, h, T, d_k)
#      ↓  QKᵀ / √d_k  + padding mask
#     attn (B, h, T, T)
#      ↓  softmax
#      ↓  attn @ V
#     ctx (B, h, T, d_k)
#      ↓  拼头 + 输出投影
#     delta (B, T, d_model)
#      ↓  x + delta，再 LayerNorm（残差连接）
#     y (B, T, d_model)
# ================================================================


import math
import unicodedata

import torch
import torch.nn as nn
import torch.nn.functional as F

# ================================================================
# 数据（附件 attention_vocab_dataset.py 的内容，原样内置）
# ================================================================
vocab = {
    "<PAD>": 0,
    "<UNK>": 1,
    "我": 2,
    "喜欢": 3,
    "学习": 4,
    "人工智能": 5,
    "Python": 6,
    "机器学习": 7,
    "很": 8,
    "有趣": 9,
    "今天": 10,
    "我们": 11,
    "使用": 12,
    "神经网络": 13,
    "进行": 14,
    "图像识别": 15,
    "自然语言": 16,
    "处理": 17,
    "模型": 18,
    "数据": 19,
}

sentences = [
    ["我", "喜欢", "学习", "人工智能"],
    ["我", "喜欢", "Python"],
    ["机器学习", "很", "有趣"],
    ["今天", "我们", "学习", "神经网络"],
    ["我们", "使用", "神经网络", "进行", "图像识别"],
    ["自然语言", "处理", "需要", "数据"],
    ["人工智能", "模型", "需要", "数据"],
    ["我", "使用", "Python", "学习", "机器学习"],
]


# ================================================================
# 0. 全局配置
# ================================================================
torch.manual_seed(42)                       # 固定随机种子，保证每次输出一致
torch.set_printoptions(precision=4, sci_mode=False)

PAD_TOKEN, UNK_TOKEN = "<PAD>", "<UNK>"
PAD_ID = vocab[PAD_TOKEN]                   # 0
UNK_ID = vocab[UNK_TOKEN]                   # 1
VOCAB_SIZE = len(vocab)                     # 20

D_MODEL = 16                                # 每个 token 的向量维度
NUM_HEADS = 4                               # 注意力头数
D_K = D_MODEL // NUM_HEADS                  # 每个头的维度 = 4

# 用"很大的负数"而不是 -inf：即使某一行被全部 mask，softmax 也不会变成 NaN
NEG_INF = -1e9


# ================================================================
# 1. 终端打印小工具（让中文表格对齐）
# ================================================================
def _disp_width(s):
    """字符串在终端中的显示宽度（中文字符占 2 列）"""
    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
               for ch in str(s))


def pad_to(s, width, align=">"):
    s = str(s)
    gap = width - _disp_width(s)
    if gap <= 0:
        return s
    return (" " * gap + s) if align == ">" else (s + " " * gap)


def title(text, char="=", width=78):
    print(char * width)
    print(text)
    print(char * width)


# ================================================================
# 2. 数据处理：文本 → Token ID → Padding
# ================================================================
def encode_sentence(sent):
    """把一个句子编码成 id 列表，同时记录词表里没有的词"""
    ids, oov = [], []
    for word in sent:
        if word in vocab:
            ids.append(vocab[word])
        else:
            ids.append(UNK_ID)              # 词表外的词统一映射到 <UNK>
            oov.append(word)
    return ids, oov


def build_batch():
    """把 sentences 转成 (B, T) 的 tensor + padding 掩码"""
    ids_list, oov_list = [], []
    for sent in sentences:
        ids, oov = encode_sentence(sent)
        ids_list.append(ids)
        oov_list.append(oov)

    max_len = max(len(ids) for ids in ids_list)     # 本批最长句长 T
    batch_size = len(ids_list)                      # 句子数 B

    # 先全部填 <PAD>，再把真实 token 放到前面
    input_ids = torch.full((batch_size, max_len), PAD_ID, dtype=torch.long)
    for i, ids in enumerate(ids_list):
        input_ids[i, :len(ids)] = torch.tensor(ids, dtype=torch.long)

    # pad_mask[i, t] = True 表示第 i 句第 t 个位置是真实词，不是 padding
    pad_mask = input_ids.ne(PAD_ID)

    return input_ids, pad_mask, ids_list, oov_list, max_len


# ================================================================
# 3. Attention Block
# ================================================================
class AttentionBlock(nn.Module):

    def __init__(self, vocab_size, d_model=16, num_heads=4, pad_id=0):
        super().__init__()
        assert d_model % num_heads == 0, "d_model 必须能被 num_heads 整除"

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.pad_id = pad_id

        # padding_idx=pad_id：<PAD> 那一行固定为全 0，且不参与梯度更新
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.qkv = nn.Linear(d_model, 3 * d_model)   # 一次算出 Q、K、V
        self.proj = nn.Linear(d_model, d_model)      # 多头拼接后的输出投影
        self.norm = nn.LayerNorm(d_model)

    def forward(self, input_ids, pad_mask=None):
        B, T = input_ids.shape
        if pad_mask is None:
            pad_mask = input_ids.ne(self.pad_id)

        # ---------- ① Embedding：id → 向量 ----------
        x = self.embed(input_ids)                                  # (B, T, d)

        # ---------- ② 一次线性变换得到 Q, K, V ----------
        qkv = self.qkv(x)                                          # (B, T, 3d)
        q, k, v = qkv.chunk(3, dim=-1)                             # 各 (B, T, d)

        # ---------- ③ 拆成多头：(B, T, d) → (B, h, T, d_k) ----------
        # 用 reshape 而不是 view：chunk 出来的是非连续视图，reshape 更安全
        q = q.reshape(B, T, self.num_heads, self.d_k).transpose(1, 2)
        k = k.reshape(B, T, self.num_heads, self.d_k).transpose(1, 2)
        v = v.reshape(B, T, self.num_heads, self.d_k).transpose(1, 2)

        # ---------- ④ 打分：QKᵀ / √d_k ----------
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)

        # ---------- ⑤ padding mask：PAD 位置不参与注意力 ----------
        # pad_mask (B, T) → (B, 1, 1, T)，广播到 (B, h, T, T)
        key_mask = pad_mask[:, None, None, :]
        scores = scores.masked_fill(~key_mask, NEG_INF)

        # ---------- ⑥ softmax：每行归一化成概率 ----------
        attn = F.softmax(scores, dim=-1)                           # (B, h, T, T)

        # ---------- ⑦ 加权求和 ----------
        ctx = torch.matmul(attn, v)                                # (B, h, T, d_k)
        ctx = ctx.transpose(1, 2).contiguous().view(B, T, self.d_model)

        # ---------- ⑧ 输出投影 + 残差连接 + LayerNorm ----------
        delta = self.proj(ctx)                                     # (B, T, d)
        y = self.norm(x + delta)                                   # ← 残差在这里

        # PAD 位置输出置零，避免脏值影响后续层
        y = y.masked_fill(~pad_mask.unsqueeze(-1), 0.0)

        return {
            "x": x,          # (B, T, d)        词向量（Attention 之前）
            "q": q,          # (B, h, T, d_k)
            "k": k,          # (B, h, T, d_k)
            "v": v,          # (B, h, T, d_k)
            "scores": scores,  # (B, h, T, T)   mask 之后的打分
            "attn": attn,    # (B, h, T, T)     注意力权重
            "ctx": ctx,      # (B, T, d)        加权组合后的上下文
            "delta": delta,  # (B, T, d)        从"其他词"融进来的增量
            "y": y,          # (B, T, d)        Attention 之后的特征
        }


# ================================================================
# 4. 各阶段打印函数
# ================================================================
def show_tokenization(ids_list, oov_list, max_len):
    title("【1】文本 → Token ID（词表外的词映射为 <UNK>）")
    print(pad_to("原始句子", 34, "<") + pad_to("Token IDs", 26, "<") + "OOV")
    print("-" * 78)
    for sent, ids, oov in zip(sentences, ids_list, oov_list):
        print(
            pad_to(" ".join(sent), 34, "<")
            + pad_to(str(ids), 26, "<")
            + (" ".join(oov) if oov else "—")
        )
    print("-" * 78)
    print(f"vocab_size = {VOCAB_SIZE}    B（句子数）= {len(sentences)}    T（padding 后长度）= {max_len}")


def show_padding(input_ids, pad_mask):
    title("【2】Padding 后的 input_ids（0 = <PAD>）")
    print(input_ids)
    print()
    print("对应的 pad_mask（True = 真实词，False = 补出来的 PAD）")
    print(pad_mask)


def show_shapes(input_ids, pad_mask, out):
    title("【3】主要阶段的 Tensor 形状")
    rows = [
        ("① 输入 token ID", "input_ids", input_ids.shape, "int64", "B=8 句, T=5"),
        ("② padding 掩码", "pad_mask", pad_mask.shape, "bool", "True=真实词"),
        ("③ 词向量", "x", out["x"].shape, "float32", "d_model=16"),
        ("④ 多头 Q", "q", out["q"].shape, "float32", "B×h×T×d_k"),
        ("⑤ 多头 K", "k", out["k"].shape, "float32", "B×h×T×d_k"),
        ("⑥ 多头 V", "v", out["v"].shape, "float32", "B×h×T×d_k"),
        ("⑦ 打分矩阵", "scores", out["scores"].shape, "float32", "每个头一张 T×T"),
        ("⑧ 注意力权重", "attn", out["attn"].shape, "float32", "softmax 后，行和为 1"),
        ("⑨ 加权和", "ctx", out["ctx"].shape, "float32", "头已拼接"),
        ("⑩ 残差增量", "delta", out["delta"].shape, "float32", "来自其他词的信息"),
        ("⑪ 最终输出", "y", out["y"].shape, "float32", "LN(x + delta)"),
    ]
    header = (pad_to("阶段", 16, "<") + pad_to("变量名", 12, "<")
              + pad_to("形状", 18, "<") + pad_to("dtype", 10, "<") + "说明")
    print(header)
    print("-" * 78)
    for stage, name, shape, dtype, note in rows:
        print(pad_to(stage, 16, "<") + pad_to(name, 12, "<")
              + pad_to(str(tuple(shape)), 18, "<") + pad_to(dtype, 10, "<") + note)
    print("-" * 78)

    n_param = sum(p.numel() for p in MODEL.parameters())
    print(f"模型总参数量 = {n_param:,}")
    print(f"其中 d_model={D_MODEL}, 头数={NUM_HEADS}, 每个头 d_k={D_K}, 缩放系数 √d_k={math.sqrt(D_K):.2f}")


def show_attention(attn, b, tokens, max_len, head_mean=True):
    """打印第 b 句的注意力权重矩阵"""
    T = max_len
    labels = list(tokens) + [PAD_TOKEN] * (T - len(tokens))
    A = attn[b].mean(dim=0) if head_mean else attn[b, 0]
    tag = "各头平均" if head_mean else "第 0 个头"

    title(f"【4】句子 {b} 的注意力权重矩阵（{tag}，行=Query，列=Key）")
    print(pad_to("Q \\ K", 14, "<") + "".join(pad_to(t, 9, ">") for t in labels))
    print("-" * (14 + 9 * T))
    for i, tok in enumerate(labels):
        line = pad_to(tok, 14, "<")
        line += "".join(pad_to(f"{A[i, j].item():.4f}", 9, ">") for j in range(T))
        print(line)
    print("-" * (14 + 9 * T))
    print("检查1：每一行的和（应全为 1.0000）")
    print("  " + "  ".join(f"{v:.4f}" for v in A.sum(dim=-1).tolist()))
    print("检查2：<PAD> 那一列（应全为 0.0000，说明 mask 生效）")
    print("  " + "  ".join(f"{A[i, -1].item():.4f}" for i in range(T)))


def show_change(out, b, tokens):
    title(f"【5】Attention 前后的特征变化（句子 {b}）")
    x, y, delta = out["x"][b], out["y"][b], out["delta"][b]
    cos = F.cosine_similarity(x, y, dim=-1)

    print(pad_to("token", 14, "<") + pad_to("‖x‖", 10, ">")
          + pad_to("‖delta‖", 12, ">") + pad_to("cos(x, y)", 12, ">") + "  说明")
    print("-" * 78)
    for i, tok in enumerate(tokens):
        note = "← 融入了其他词的信息" if cos[i].item() < 0.999 else "← 几乎没变"
        print(pad_to(tok, 14, "<")
              + pad_to(f"{x[i].norm().item():.4f}", 10, ">")
              + pad_to(f"{delta[i].norm().item():.4f}", 12, ">")
              + pad_to(f"{cos[i].item():.4f}", 12, ">") + "  " + note)
    print("-" * 78)
    print("最终输出 y = LayerNorm( x + delta )")
    print()
    last = len(tokens) - 1          # 最后一个真实词（注意不是 padding 位）
    print(f"『{tokens[last]}』这个 token 的向量（前 6 维）：")
    print("  Attention 前 x :", [round(v, 4) for v in x[last, :6].tolist()])
    print("  Attention 后 y :", [round(v, 4) for v in y[last, :6].tolist()])


# ================================================================
# 5. 主流程
# ================================================================
if __name__ == "__main__":
    # ---- 数据处理 ----
    input_ids, pad_mask, ids_list, oov_list, max_len = build_batch()

    show_tokenization(ids_list, oov_list, max_len)
    print()
    show_padding(input_ids, pad_mask)
    print()

    # ---- 建模 & 前向 ----
    MODEL = AttentionBlock(
        vocab_size=VOCAB_SIZE,
        d_model=D_MODEL,
        num_heads=NUM_HEADS,
        pad_id=PAD_ID,
    )
    MODEL.eval()

    with torch.no_grad():
        out = MODEL(input_ids, pad_mask)

    show_shapes(input_ids, pad_mask, out)
    print()

    # ---- 观察注意力与特征变化 ----
    sent0 = sentences[0]          # ["我", "喜欢", "学习", "人工智能"]
    show_attention(out["attn"], b=0, tokens=sent0, max_len=max_len)
    print()
    show_change(out, b=0, tokens=sent0)
    print()

    title("【6】结论", "-")
    print("1. 每个 token 从 d_model 个数字，变成「融合了全句信息」的 d_model 个数字；")
    print("2. 权重矩阵每一行之和为 1，是「从哪些词取了多少信息」的分配比例；")
    print("3. <PAD> 列恒为 0，说明 padding 不参与注意力计算；")
    print("4. 当前是随机初始化，权重接近均匀分布，还没有语义——")
    print("   训练之后才会出现「人工智能更关注学习」这类模式。")
    title("完成", "=")

Transformer的本质实际上是一个encoder-decoder的结构。
其抛弃了传统的 `CNN` 和 `RNN`，整个网络结构完全由 `Attention` 机制组成，并且采用了 `6` 层 `Encoder-Decoder` 结构。
![[Pasted image 20241202212223.png|400]]
# encoder-decoder
以其中一个encoder-decoder为例：
![[Pasted image 20241202212301.png|400]]
- **编码器**负责把自然语言序列映射成为隐藏层（上图第2步），即含有自然语言序列的数学表达。
- **解码器**把隐藏层再映射为自然语言序列，从而使我们可以解决各种问题

整个工作流程如下：
1. 输入自然语言序列到编码器: Why do we work?(为什么要工作)；
2. 编码器输出的隐藏层，再输入到解码器；
3. 输入 <𝑠𝑡𝑎𝑟𝑡> (起始)符号到解码器；
4. 解码器得到第一个字"为"；
5. 将得到的第一个字"为"落下来再输入到解码器；
6. 解码器得到第二个字"什"；
7. 将得到的第二字再落下来，直到解码器输出 <𝑒𝑛𝑑> (终止符)，即序列生成完成。
## encoder
![[Pasted image 20241202212506.png|550]]
以encoder为例，分为4个部分介绍
### 1. Embedding和位置嵌入（𝑝𝑜𝑠𝑖𝑡𝑖𝑜𝑛𝑎𝑙 𝑒𝑛𝑐𝑜𝑑𝑖𝑛𝑔）
#### （1）**输入和分词**（Tokenization）
本首先被分词器（Tokenizer）分成词或子词（subwords）。假设`我们为什么工作`被分解为以下词：
- `我们`、`为什么` 、`工作`
- `我`、`们`、`为`、`什`、`么`、`工`、`作`
输入`X` 维度为`[batch size, sequence length]`的数据
- `batch size` 由于只有一句话为 `1`
- `sequence length` 是句子的长度，在此为 `7` 
#### （2）**embedding**
我们不能直接将这句话输入到**encoder**中，因为 `Tranformer` 不认识，需要先进行**字嵌入（embedding）**，即**文字到字向量**的转换。通过`Word2Vec` 

每个subword会被映射到一个固定维度的向量空间，这个过程是通过预训练的词嵌入矩阵（Embedding Layer）实现的

假设词嵌入的维度（`embedding dimension`）为 `d`，那么subword会被转换为一个 `d` 维的向量。
如果词嵌入的维度是 512，那么每个词就会被映射为一个大小为 `512` 的向量：`我们` → `[w1, w2, ..., w512]`。整个句子最终得到下图矩阵
![[Pasted image 20241202213009.png|500]]
$X_{embedding}$ 为 `[batch size, sequence length, embedding dimension]`
`embedding dimension` 的大小由 `Word2Vec` 算法决定，`Tranformer` 采用 `512` 长度的字向量。所以$X_{embedding}$的维度是 `[1, 7, 512]`
#### （3） **位置嵌入（positional encoding）**
在文字序列中`吃饭没`、`没吃饭`、`没饭吃`、`饭吃没`、`饭没吃`，同样三个字，顺序颠倒，所表达的含义就不同了。

文字的位置信息很重要，`Tranformer` 没有类似 `RNN` 的循环结构，没有捕捉顺序序列的能力。

为了保留这种位置信息交给 `Tranformer` 学习，我们需要用到**位置嵌入**。`Tranformer` 采用的是 `sin-cos` 规则，使用了 `sin` 和 `cos` 函数的线性变换：
$$\begin{align}
& PE_{(pos,2i)}=\text{sin}(\frac{pos}{10000^{2i/d_{model}}})\\
& PE_{(pos,2i+1)}=\text{cos}(\frac{pos}{10000^{2i/d_{model}}})\\
\end{align}$$
-  `pos` 是对应字在句中的位置，取值 `[0, 𝑚𝑎𝑥 𝑠𝑒𝑞𝑢𝑒𝑛𝑐𝑒 𝑙𝑒𝑛𝑔𝑡ℎ)`
- `i` 是`𝑒𝑚𝑏𝑒𝑑𝑑𝑖𝑛𝑔 𝑑𝑖𝑚𝑒𝑛𝑠𝑖𝑜𝑛` ，取值范围是 `[0, 𝑒𝑚𝑏𝑒𝑑𝑑𝑖𝑛𝑔 𝑑𝑖𝑚𝑒𝑛𝑠𝑖𝑜𝑛)`
```python
# 导入依赖库
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import math

def get_positional_encoding(max_seq_len, embed_dim):
    # 初始化一个positional encoding
    # embed_dim: 字嵌入的维度
    # max_seq_len: 最大的序列长度
    positional_encoding = np.array([
        [pos / np.power(10000, 2 * i / embed_dim) for i in range(embed_dim)]
        if pos != 0 else np.zeros(embed_dim) for pos in range(max_seq_len)])
    positional_encoding[1:, 0::2] = np.sin(positional_encoding[1:, 0::2])  # dim 2i 偶数
    positional_encoding[1:, 1::2] = np.cos(positional_encoding[1:, 1::2])  # dim 2i+1 奇数
    # 归一化, 用位置嵌入的每一行除以它的模长
    # denominator = np.sqrt(np.sum(position_enc**2, axis=1, keepdims=True))
    # position_enc = position_enc / (denominator + 1e-8)
    return positional_encoding
    
positional_encoding = get_positional_encoding(max_seq_len=100, embed_dim=16)
plt.figure(figsize=(10,10))
sns.heatmap(positional_encoding)
plt.title("Sinusoidal Function")
plt.xlabel("hidden dimension")
plt.ylabel("sequence length")
```
假设位置编码的维度与词嵌入的维度相同，那么每个位置的编码（如位置 1 等）会与每个词的embedding向量按元素相加，形成新的词向量，包含了该词的语义信息和它在句子中的位置信息：
有位置 1的编码向量 `[p1, p2, ..., p512]`，得到`我们`在位置 1的向量：
词向量 + 位置编码 = `[w1 + p1, w2 + p2, ..., w512 + p512]`
#### （4）**生成的最终矩阵**
经过embedding和positional encoding后，词被转化为一个个向量序列，且每个词的向量大小为 `embedding dimension`。最终获得矩阵$X'_{embedding}$与$X_{embedding}$的shape相同，为`[batch size, sequence length, embedding dimension]`
### 2. 自注意力层
![[Pasted image 20241203152205.png]]
1. 将$embedding+positional encoding$得到矩阵$X'_{embedding}$
2. 对其分配权重，做线性映射获得三个矩阵：
$$\begin{align}
& \mathbf Q =Linear(\mathbf X'_{embedding})=\mathbf X'_{embedding}\cdot \mathbf W_Q\\
& \mathbf K =Linear(\mathbf X'_{embedding})=\mathbf X'_{embedding}\cdot \mathbf W_K\\
& \mathbf V =Linear(\mathbf X'_{embedding})=\mathbf X'_{embedding}\cdot \mathbf W_V\\
\end{align}$$
![[Pasted image 20241203153204.png|350]]
维度shape不变
3. 准备多头注意力机制：首先定义hyper `h`即多头数量，要求`embedding dimension`能整除于`h`，即将在`embedding dimension`维度将三个矩阵分割为`h`份
![[Pasted image 20241203153501.png|400]]
此时$\mathbf Q$、$\mathbf K$、$\mathbf V$的shape为：`[batch size, sequence length, h,embedding dimension/h]`
对其交换`sequence length, h`位置，便于后续计算：`[batch size,h, sequence length,embedding dimension/h]`
多头的意义在于，$\mathbf Q\mathbf K^T$ 得到注意力矩阵，它可以表示每个字与其他字的相似程度。因向量的点积值越大，说明两个向量越相似。
![[Pasted image 20241203154226.png]]
可见$\mathbf Q\mathbf K^T$注意力矩阵如下
![[Pasted image 20241203154334.png]]
$c1c1$即表示第一个词和第一个词的相关性（注意力机制），整个第一行即求几个词的相关性：
$$
\text{Attention}(Q,K,V)=\text{softmax}(\frac{QK^T}{\sqrt{d_k}})V
$$
使用softmax归一化后，**每个词和其他词的注意力权重和为1**
之后用其对矩阵$\mathbf V$加权：
![[Pasted image 20241203155210.png|350]]
最终得到的**每个字向量中都含有整句话所有词向量的信息**，并且shape为`[batch size,h, sequence length,embedding dimension/h]`不变
### 3. residual和层归一
![[Pasted image 20241203163026.png]]
#### （1）residual（Add）
得到注意力加权后的$\mathbf V$，交换其shape： `[𝑏𝑎𝑡𝑐ℎ 𝑠𝑖𝑧𝑒, 𝑠𝑒𝑞𝑢𝑒𝑛𝑐𝑒 𝑙𝑒𝑛𝑔𝑡ℎ, 𝑒𝑚𝑏𝑒𝑑𝑑𝑖𝑛𝑔 𝑑𝑖𝑚𝑒𝑛𝑠𝑖𝑜𝑛]`使其与$X'_{embedding}$一致，将它们residual：
$$
X'_{embedding}+\text{Attention}(Q,K,V)
$$
之后每个模块的运算都需要residual，训练时梯度可以直接走捷径反传到最初始层：
$$
\mathbf Y=\mathbf X +SubLayer(\mathbf X)
$$
#### （2）LayerNorm（Norm）
把隐藏层归一为标准正态分布，也就是 `𝑖.𝑖.𝑑` 独立同分布， 以起到加快训练速度， 加速收敛的作用。
$$\begin{align}
& 以行求均值：\mu_i=\frac{1}{m}\sum\limits^m_{i=1}x_{ij}\\
&以行求方差:\sigma^2_j=\frac{1}{m}\sum\limits^m_{i=1}(x_{ij}-\mu_j)^2\\
&
LayerNorm(x)=\alpha \odot \frac{x_{ij}-\mu_{i}}  {\sqrt{\sigma^{2}_{i}+\epsilon}} + \beta
\end{align}$$
- 用**每一行**的**每一个元素**减去**这行的均值**，再除以**这行的标准差**，从而得到归一化后的数值，ϵ是为了防止除0
- 引入两个可训练参数$\beta、\alpha$来弥补归一化中损失的信息，注意$\odot$表示元素相乘而不是点积
单头：
```python
class ScaledDotProductAttention(nn.Module):
    ''' Scaled Dot-Product Attention '''
​
    def __init__(self, temperature, attn_dropout=0.1):
        super().__init__()
        self.temperature = temperature
        self.dropout = nn.Dropout(attn_dropout)
​
    def forward(self, q, k, v, mask=None):
        # self.temperature是论文中的d_k ** 0.5，防止梯度过大
        # QxK/sqrt(dk)
        attn = torch.matmul(q / self.temperature, k.transpose(2, 3))
​
        if mask is not None:
            # 屏蔽不想要的输出
            attn = attn.masked_fill(mask == 0, -1e9)
        # softmax+dropout
        attn = self.dropout(F.softmax(attn, dim=-1))
        # 概率分布xV
        output = torch.matmul(attn, v)
​
        return output, attn
```
多头：
```python
class MultiHeadAttention(nn.Module):
    ''' Multi-Head Attention module '''

    # n_head头的个数，默认是8
    # d_model编码向量长度，例如本文说的512
    # d_k, d_v的值一般会设置为 n_head * d_k=d_model，
    # 此时concat后正好和原始输入一样，当然不相同也可以，因为后面有fc层
    # 相当于将可学习矩阵分成独立的n_head份
    def __init__(self, n_head, d_model, d_k, d_v, dropout=0.1):
        super().__init__()
        # 假设n_head=8，d_k=64
        self.n_head = n_head
        self.d_k = d_k
        self.d_v = d_v
        # d_model输入向量，n_head * d_k输出向量
        # 可学习W^Q，W^K,W^V矩阵参数初始化
        self.w_qs = nn.Linear(d_model, n_head * d_k, bias=False)
        self.w_ks = nn.Linear(d_model, n_head * d_k, bias=False)
        self.w_vs = nn.Linear(d_model, n_head * d_v, bias=False)
        # 最后的输出维度变换操作
        self.fc = nn.Linear(n_head * d_v, d_model, bias=False)
        # 单头自注意力
        self.attention = ScaledDotProductAttention(temperature=d_k ** 0.5)
        self.dropout = nn.Dropout(dropout)
        # 层归一化
        self.layer_norm = nn.LayerNorm(d_model, eps=1e-6)

    def forward(self, q, k, v, mask=None):
        # 假设qkv输入是(b,100,512),100是训练每个样本最大单词个数
        # 一般qkv相等，即自注意力
        residual = q
        # 将输入x和可学习矩阵相乘，得到(b,100,512)输出
        # 其中512的含义其实是8x64，8个head，每个head的可学习矩阵为64维度
        # q的输出是(b,100,8,64),kv也是一样
        q = self.w_qs(q).view(sz_b, len_q, n_head, d_k)
        k = self.w_ks(k).view(sz_b, len_k, n_head, d_k)
        v = self.w_vs(v).view(sz_b, len_v, n_head, d_v)

        # 变成(b,8,100,64)，方便后面计算，也就是8个头单独计算
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

        if mask is not None:
            mask = mask.unsqueeze(1)   # For head axis broadcasting.
        # 输出q是(b,8,100,64),维持不变,内部计算流程是：
        # q*k转置，除以d_k ** 0.5，输出维度是b,8,100,100即单词和单词直接的相似性
        # 对最后一个维度进行softmax操作得到b,8,100,100
        # 最后乘上V，得到b,8,100,64输出
        q, attn = self.attention(q, k, v, mask=mask)

        # b,100,8,64-->b,100,512
        q = q.transpose(1, 2).contiguous().view(sz_b, len_q, -1)
        q = self.dropout(self.fc(q))
        # 残差计算
        q += residual
        # 层归一化，在512维度计算均值和方差，进行层归一化
        q = self.layer_norm(q)

        return q, attn
```
### 4. 前馈网络
![[Pasted image 20241203162935.png]]
```python
class PositionwiseFeedForward(nn.Module):
    ''' A two-feed-forward-layer module '''

    def __init__(self, d_in, d_hid, dropout=0.1):
        super().__init__()
        # 两个fc层，对最后的512维度进行变换
        self.w_1 = nn.Linear(d_in, d_hid) # position-wise
        self.w_2 = nn.Linear(d_hid, d_in) # position-wise
        self.layer_norm = nn.LayerNorm(d_in, eps=1e-6)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        residual = x

        x = self.w_2(F.relu(self.w_1(x)))
        x = self.dropout(x)
        x += residual

        x = self.layer_norm(x)

        return x
```
以ResNet_18为例，18指的是带有权重的层，*包括卷积层和全连接层，不包括池化层和BN层*。
![[Pasted image 20240919202641.png]]

![[Pasted image 20240919203554.png|300]]
开头没有残差块的$(7*7,64)$conv为layer_1，之后每四个conv为一个layer（对应上图蓝（layer_2）、棕（layer_3）、黄（layer_4）、粉（layer_5）四种颜色）
从layer_2开始，每层都有两个残差块，并且每个残差块具有2个卷积层。
![[4. 模型解析 2024-09-19 21.09.39.excalidraw]]

# 梯度消失和梯度爆炸：
在反向传播中：
$$\begin{align*} 
& w_j = w_j -  \alpha \frac{\partial J(\overrightarrow{w},b)}{\partial w_j} \tag{7}  \; & \text{for j = 0..n-1}\newline
& b\ \ = b -  \alpha \frac{\partial J(\overrightarrow{w},b)}{\partial b}  
\end{align*}
$$
假如每层梯度，那么每反向一层，都要乘一个小于1的梯度。当层数越多，最后层的梯度将趋于0。而梯度爆炸则是每层梯度大于1。

**深度学习退化现象**：
1. 深度网络具有强大的表达能力，容易在训练数据上过度拟合，导致在测试集上的性能下降。
2. 低级特征丢失：过深的网络可能过于关注高级特征的学习和表达，而忽略了低级特征的重要性，从而丧失了一些有效的特征表示能力。

**跳跃连接（skip connection）** ：将输入和输出相加，实现了从底层到顶层的直接信息传递。有助于梯度的流动，缓解梯度消失和梯度爆炸，从而使得训练更深层的网络成为可能。

残差块的关键即在于：恒等映射$y=F(x)+x$。网络在最差的情况下也能使输入作为输出，即增加的层仅复制输入的特征，至少使得网络不会出现退化
#### 残差块
残差块里首先有2个有相同输出通道数的3×3卷积层。 
每个卷积层后接一个批量规范化层和ReLU激活函数。然后我们通过跨层数据通路，跳过这2个卷积运算，将输入直接加在最后的ReLU激活函数前。
![[Pasted image 20240919211723.png|200]]
这要求2个卷积层的输出与输入形状一样，从而使它们可以相加。
卷积层相加和Concat的叠加不同。
**上方网络中实线部分**

**经过残差块后通道数改变**，就需要引入一个额外的$1\times1$卷积层来将输入x升维后再做相加运算。**上方网络中虚线部分**
![[Pasted image 20240919211755.png|300]]

1. 从棕色的layer_3开始，第一个残差块的第一个卷积层的stride为2，导致特征图尺寸减半。并且每层的维度（channel）也发生了变化。
2. 此时残差与输出不是直接相加的，因为维度不匹配，*通道需要变为2倍，特征图尺寸减半（即stride=2）*，也就是经过彩图中虚线连接的残差块，而layer_3的第二个conv后的实线部分代表可以直接相加。

先定义block类，并实现block内的前向传播
```python
b1 = nn.Sequential(nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3),
                   nn.BatchNorm2d(64), nn.ReLU(),
                   nn.MaxPool2d(kernel_size=3, stride=2, padding=1))
 
def resnet_block(input_channels, num_channels, num_residuals,
                 first_block=False):
    blk = []
    for i in range(num_residuals):
        if i == 0 and not first_block:
            blk.append(Residual(input_channels, num_channels,
                                use_1x1conv=True, strides=2))
        else:
            blk.append(Residual(num_channels, num_channels))
    return blk
 
 
b2 = nn.Sequential(*resnet_block(64, 64, 2, first_block=True))
b3 = nn.Sequential(*resnet_block(64, 128, 2))
b4 = nn.Sequential(*resnet_block(128, 256, 2))
b5 = nn.Sequential(*resnet_block(256, 512, 2))
 
net = nn.Sequential(b1, b2, b3, b4, b5,
                    nn.AdaptiveAvgPool2d((1,1)),
                    nn.Flatten(), nn.Linear(512, 10))
```
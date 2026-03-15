由何恺明大佬提出，解决了深度CNN模型难训练的问题。通过残差学习（Residual learning）发挥出网络深度的作用
# 实战
![[VGG_Net.jpeg|500]]
## 读网络

VGGNet中包含了A、A-LRN、B、C、D、E五种版本，以下为C版本。
**通道**：是同时并行处理的任务数，如RGB图像的三个通道的图片同时处理。
input: $(244*244*3)$的RGB三通道图像：  
1.  进入conv3-64: 表示有64个$3*3$的卷积核，每个卷积核生成一个feature map(特征图)，输出64个通道（特征图）。
	- 特征图宽和高度为：$(\frac{h-K+2P}{S}+1,\frac{w-K+2P}{S}+1)=$
	- input_channel:3,out_channels:64，通过BatchNorm层和Relu层
1.  进入conv3-64: input_channel:64,out_channels:64。conv = (64,64)  ，通过BatchNorm层和Relu层
2.  经过maxpooling:采用$2×2$的池化核,下一个conv通道是128。于是stride = 2，特征图w、h减半，通道不变。  

3. 进入conv3-128: input_channel:64,out_channels:128  
4. 进入conv3-128: input_channel:128,out_channels:128  
...  
进入FC层前，先将特征图用`view(-1,7*7*512)`展平
FC-1000输出1000个分类，最后用cov代替了三个全连接层:  
1. conv(512,256)  
2. conv(256,10)：输出10个class分数

---
jupyter:
  jupytext:
    cell_metadata_filter: -all
    formats: ipynb,md
    text_representation:
      extension: .md
      format_name: markdown
      format_version: '1.3'
      jupytext_version: 1.19.4
  kernelspec:
    display_name: Python 3
    language: python
    name: python3
---

# pytorch库基本组成
- .tensor 
- nn.net
- .optimizer 
# 数组的创建  
x = torch.arange(12)
- 生成0-12的数组  
y = x.shape 
 -  torch.Size([12])  
z = x.numel() 
- 输出标量
h = x.reshape(3,4)  

i = torch.zeros((2,3,4) )  

j = torch.ones((1,2,3))  

X = torch.tensor([[1,2,3], [4,5,6]])  
- 直接创建数组
Y  =X.shape  

x = torch.normal(mean,std,size) 均值，标准差，张量形状
### 2. 算术运算
- 使用哈马丹积，对逐个元素进行按位运算python
#%%  
# 算数求值 ，直接按位计算  
# 哈马丹积  

### 3. 张量拼接



# 数组的拼接  
x = torch.arange(16,dtype=torch.float32).reshape((4,4))  
y =  torch.tensor([[2,1,4,3],[3,2,4,5],[6,5,4,5],[3,3,2,1]])  
- 按维度拼接  ：axis = 1;
	- 对那个轴拼，哪个轴就消失
-  可以使用 keepdimension = true 保持维度  
z =torch.cat((x,y), dim = 0) 

print(z)  
### 4. 比较运算

```python
#%%  
# 张量的赋值运算  
x == y  
```

### 5. 求和

```python
#%%  
# 求和  
x.sum()  
```

---

## 三、广播机制（Broadcasting）

### 1. 广播示例

```python
#%%  
## 广播机制  
# 广播机制适用于对维度不同的数组操作执行  
a = torch.arange(3).reshape((3,1))  
b = torch.ones(2).reshape((1,2))  
print(a)  
print(b)  
print(a+b)  
```

### 2. 广播条件

-  对标量广播 ： a(张量） + b
  - 从右到左逐个比较维度。  
-  维度要么相等，要么有一个为 1 才能进行广播。

---

## 四、元素的访问与修改

```python
#元素的访问 和特定元素的写入  
x = torch.arange(12).reshape((3,4)) #从 0 开始  
print(x[-1]) # 访问最后一个元素  
x[1,2] = 9  
print(x)  
```

---

## 五、原地操作与地址变化

```python
#%%  
# 元素地址的检索  
X = torch.zeros(12).reshape((3,4))  
Y = torch.arange(12).reshape((3,4))  
before = id(Y)  
Y = Y + X  # 创建新对象时地址发生改变  
id(Y) == before  
Z = Y  
before_Z =id(Z)  
Z.add_(X) # 带有下划线时进行园地操作  
z[:] = x + y # 切片赋值也是原地赋值的一种  
print(id(Z) == before_Z) # 原地操作时数据不发生改变  


# 了解了两种赋值方法： 下划线函数法和 切片赋值法都是原地赋值的一种  
```

---

## 六、PyTorch 与 NumPy 互转

```python
#%%  
#pytorch 和  numpy 的转换  
A = X.numpy()  
B = torch.tensor(A)  
type(A),type(B)  
a = torch.  
```

---

## 七、数据预处理（CSV文件操作）

### 1. 创建CSV文件

```python
#%%  
#数据预处理  
  
# 文件的操作  
  
# 创建文件  
# 创建文件一般使用os库 ， 关键操作在于makedirs，提供拼接的参数，  
# 修改文件 使用 with open (data_file,import os  
os.makedirs(os.path.join('...','data'),exist_ok=True) # exist_ok防止重复报错  
data_file = os.path.join(os.path.join('...','data'),'data.csv')  
with open(data_file,'w') as f: # w代表write , f是简写  
    f.write('a,b,c\n')  
    f.write('a,b,c\n')  
    f.write('a,b,NA\n')  
```

### 2. 读取CSV文件

```python
# 读取文件 ，一般使用  pandas库存  
import pandas as pd  
data =pd.read_csv(data_file)  
print(data)  
data # 自动使用html实现  
```

### 3. 处理缺失值（数值型）

```python
#%%  
# 对数字插值/删除  
inputs, outputs = data.iloc[:, 0 :2],data.iloc[:,3] # index loaction ,访问指定数据的地址  
inputs = inputs.fillna(inputs.mean())  
# 填充 数字型下的NA位置并使用 均值替代  
print(inputs)  
```

### 4. 处理缺失值（类别型）

```python
#%%  
# 对类别值的操作  
inputs = pd.get_dummies(inputs,dummy_na = True,dtype= int) # 把缺失值当成 独立类别处理  
print(inputs)  
```

### 5. 转换为张量

```python
#%%  
# 把CSV 转化成 tensorimport torch  
x,y = torch.tensor(inputs.values),torch.tensor(outputs.values)
```

---

## 八、矩阵运算

### 1. 转置

```python
import torch  
# 矩阵的转置  
A = torch.randn(2,3)  
A.T  
print(A.T)  
```

### 2. 克隆与引用

```python
#%%  
 B = A.clone()  
#%%  
print(id(B) == id(A))  
B = A  
print(id(B) == id(A)) # .clone()创建地址不同的拷贝  
```

### 3. 按维度求和与平均

```python
#%%  
# 按维求和  
A = torch.randn(2,3,5)  
B =A.sum(axis = 0)  
print(B)  
B = A.sum(axis =1)  
print(B)  
C =A.sum(axis =2 )  
print(C)  
  
# 按维求平均  
x = torch.randn(2,3)  
y =x.mean(axis=1)  
print("the mean of x along the axis =1 is ",y)  
# 按维拼接  
```

### 4. 点积与矩阵乘法

```python
#%%  
# dot product  
x = torch.randn(3)  
y = torch.randn(3)  
# dot.传入一维数组  
  
print(torch.dot(x,y))  
A = torch.randn(2,3)  
B = torch.randn(3,6)  
print(torch.matmul(A,B)) # matrix multplication  
print(torch.mm(A,B))  
print(A @ B ) # 语法糖  
```

---

## 九、范数计算

```python
#%%  
torch.norm(x)  
#%%  
# l1 范数： 直接每个元素进行绝对值的求和  
L1_norm = torch.norm(x,p=1 )  
# l2 范数： 每个元素的平方和求根  
L2_norm = torch.norm(x,p=2)  
print(L1_norm)  
print(L2_norm)
```

## 矩阵求导：
+ 关于布局 ：
	+ 给定向量 x,标量 y, 
	+ par x /par y 是一个列向量（ 维持了分子） ，
	+ 那么就是 分子布局 
	
- 对谁求导，输入值就是谁 
### 标量对向量的求导
 $$
\frac{\partial y}{\partial \mathbf{x} }= \begin{bmatrix}
\frac{\partial y}{\partial x_{1} },\frac{\partial y}{\partial x_{2}},\dots,\frac{\partial y}{\partial x_{n}}
 \end{bmatrix}
$$

- 常用的求导案例： 
- ![[Pasted image 20260625193805.png]]
-  注意到这里 sum(x) /x 结果是 **n维度** 向量 
- 内积的规则： （推导微分计算 ——） 
### 向量对标量的求导 
- 向量要使用归一化（why?) 

### 向量对向量的求导 ： 
 在分子布局下 ，列向量的每一个元素 对列向量求导是行向量 ，按照列向量展开就是 Jacobi矩阵


![[5802ee52a01a77252d040fcaf458711c.jpg]]


# 链式法则 


# 自动求导 
- 本质 ： 利用链式法则 ，把代码分解成 操作子 ，把计算表示成 无环图 
## 正向法则：
输入一个值，输出一个函数值（loss函数） 


## 反向传播 

- 反向传播等于 反向执行图+ 减枝

- 计算的复杂度
		-  空间复杂度（运行所需的空间）
				- 线性对数阶：O(nlogn)
				- [复杂度简介 - OI Wiki](https://oi-wiki.org/basic/complexity/)(学习主定理)
		- 时间复杂度（运行所需的时间） 
- 反向传播的复杂度：


对谁求导（.backwards) ,那么梯度就存储在谁的 .grad里面

### APIS：
- x.requires_grad_(True) 
	- 打开梯度
- x.grad 显示梯度
- y.backward()
	- 反向传播
- x.grad.zero()
	- 梯度清零
- y.detach()
	- y常数化

# 回归问题
回归问题关注预测值和真实值的差异 ，
- 使用Loss, R^2 评估
- 
 
# 线性回归
- 回归
- 线性： 可以理解是单层神经网络
- 训练数据

给定损失函数 $y=0.5(y-\hat{y})^{2}$, 
## 最小化损失 
- 给定 y =wx +b ,选取 w,b使得loss最小


### 显示解
- 线性回归具有显示最优解

## 线性回归的实现 

# 基础优化算法 
- 本质上就是在求解一个函数的最小值
- 核心参数是 ：学习率和 批量大小 
## 梯度下降算法
- 梯度学习算法是沿着 梯度的 **反方向** 求解参数
	-  **给定一个初始值**并 使用以下公式
$W_{t}=W_{t-1}-\alpha \frac{\partial l}{\partial W_{t-1}}$
- $\alpha$ 叫做学习率，也叫超参数 （hyperprameter) 
	- 

## 小批量随机梯度下降
我们使用最普通的损失函数： 
$$
loss = \frac{1}{b} \Sigma_{i\in I_{b} }l(X_{i},y_{i},w)

$$


# 线性回归的实现 
核心步骤如下： 
- 定义线性函数
	- 矩阵乘法
	- 添加噪音
-  小批次读取
	- 获取数组
	- 打乱数组
	- 按批次顺序添加
		- python的生成器函数
-  定义初始化模型
	- 

# 分类问题
- 分类问题输入的是向量，输出的是数据 
- 输入向量经过线性变换 ，在激活函数作用下变成概率（前向传播）
- 适用损失函数判断 损失
- 使用反向传播求解梯度 
- 更新参数 
## 激活函数 
- 把数据转化成概率 
### sigmond 函数 
$$
f(x)= \frac{1}{e^x-1} 
 
$$
 - 适用于二分类 
### tanh(x)
$$
\tanh(x) = \frac{1-e^{ 2x }}{1+e^{ 2x }}

$$
### ReLU激活函数 
rectified linear unit 

$$
\mathrm{Re}LU(x) = max(x,0)
$$

## soft max 回归
 - 适用于多分类问题
 - 计算公式
$$
\hat{y}_{i} = \frac{\exp(o_{i})}{\Sigma_{k}\exp(o_{k})}
$$

## 独热编码 one-hot coding 
- 对于多分类问题，考虑使用多组正交的向量来描述每组数据
# 损失函数 

- MSE/L2 loss 均方损失
	-  
- MAE/l1 loss函数 
	- 
- Huber Robust Loss
	$$
l = |l-l'| ,l<1

$$
$$
l = 0.5(l-l')^{2}
$$
- Cross enptropy 交叉熵
$$
H(p,q) =\Sigma_{i} -p_{i}\log(q_{i})
$$
# 感知机

 - 对比三大类型输入和输出： 
	 - 回归：具体值
	 - 感知机：二分类的特殊值（-1/1）
	 - softmax： 输出是 **概率** 的分类 

- 数学结构
$$
o = \sigma(<w,x>+b)  ,\sigma(x) = {1(x>0) /-1} 
$$
## 感知机的更新 
- 感知机的更新本质就是 梯度下降和 loss函数的叠加


$$
\begin{align}
 & if \ y_{i}|w_{i}x+b| \leq 0: \\ &  &  w_i=y_ix _{i}+ w  \\
 &   & b =b+y_{i} \\
\end{align}
$$
- 如果输出小于0，认为分类错误，进行框架迭代 ；

## 感知机收敛定理 
$$
y(x^Tw+b)\geq \rho

$$
- 对于 $\lvert \lvert w \rvert \rvert^{2}+b^{2}\leq 1$ ,感知机在 $(r^{2}+1)/\rho^{2}$ 
 后收敛
 - proof: 
- 感知机的收敛速度不依赖于 b^2 的大小
## 决策边界 
- 单层感知机不能处理XOR类问题（输入端不同，输出端为0）

- 表现为在训练数据集上跑的好 ，但是在测试集跑的差
- 需要 **验证集** 防止过拟合 
- **验证集一定不能和测试集混在一起 **

# 多层感知机
- 多层感知机能够解决线性不可分问题 
## 输入层

## 隐藏层
- 隐藏层的可调的数据是 **超参数** ,包括
	- 隐藏层数
	- 每层隐藏层的 大小 

### 超参数的选择 

## 输出层

## 用多层感知机实现XOR 
# 选择模型 

# k-则 交叉验证 (k fold validation )

## 算法
- 把数据集分成k份，同时遍历把第k份变成验证集
```python

```
## 误差 
# 训练误差和泛化误差
- 训练误差 ：
- **泛化误差** ： 模型在新数据上的 误差 ，体现一个能力 

## 过拟合 和欠拟合 
- 解释模型在新数据集上的表现 
- 欠拟合和过拟合
	- 当模型越复杂 ，训练数据集越**小**  ，模型越容易过拟合 overfitting 

## 模型容量 
- 模型容量 描述模型的拟合的能力 
- 模型容量会导致 泛化误差先降后升

![[Pasted image 20260706220250.png]]

## 模型容量的估计 
- 相同模型好比较 ，不同模型难比较 （e.g 随机树森林和 神经网络） 
- 模型容量的参数： 
	- 参数个数 
	- 参数值的选择范围
	- 
### VC维： 
 - VC维解释了模型为何能够学习
 - d维线性空间的 分类器的VC维是 d+1(最多分类出d+1个类)
![[Pasted image 20260706221114.png]]
 - **训练集大小至少是 VC 维度的 10 倍。**

### 数据复杂度 
- 样本个数 
- 样本元素个数
- 时间空间结构 
- 多样性
- 模型容量需要匹配数据的复杂度 

# 权重衰退 Weight Decay 
- 权重衰退可以用来解决过拟合问题 
	-  我们使用 均方范数作为硬性限制时：
$$
loss = loss(x) + w^{2} (where  \ los s \ is  \ the \ cross \ entropy \ loss)
$$
其中：
$$
\lvert \lvert w \rvert  \rvert^{2} \leq \theta 
$$
		 - $\theta$ 意味着更强的正则项
	 -  对于均方范数作为柔性限制时： 
	 $$
loss = loss(x) + \lambda \lvert \lvert w \rvert  \rvert ^{2} 
$$
		-  其中 lambda所在项叫做 惩罚项 
![[Pasted image 20260707112430.png]]

# Dropout  丢弃法 
- Dropout作用在隐藏全连接层的输出上， 通过对 x施加随机 **无偏变换** ，防止过拟合
- 丢弃法常作用在 多层感知机的 隐藏层的输出上
- 丢弃概率是控制模型复杂度的超参数  
- ![[Pasted image 20260707121024.png]]
# 数值稳定性 

# 卷积 
input ， channel 
卷积核（kernel)：
bias 
feature map 

通过 卷积核 局部映射压缩数据
## 卷积计算
y= kx + b ; 其中 kx为逐位相加
## 单通道单卷积核

## 多通道 多卷积核


# 感受野 congitive field

## 局部感受野
卷积 扫描的 位置 

## 深层网络的 感受野计算 
$$
R_{FL}​=R_{FL-1}​+(kl​−1)×∏^{i=1}_{l−1​}s_{i}​
$$

Rfl: congitive field
kl  :kernel 大小 
	si: 步长，滑动的格数
	
# 权值共享： 
整个 卷积公用一个 卷积核

# example1
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# 设定随机种子，保证可复现性
torch.manual_seed(42)
np.random.seed(42)

# 定义专家模型，每个专家专注于一个领域
class Expert(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(Expert, self).__init__()
        self.fc1 = nn.Linear(input_dim, 64)
        self.fc2 = nn.Linear(64, output_dim)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        return self.fc2(x)

# 定义门控网络（Gating Network）
class GatingNetwork(nn.Module):
    def __init__(self, input_dim, num_experts):
        super(GatingNetwork, self).__init__()
        self.fc = nn.Linear(input_dim, num_experts)
    
    def forward(self, x):
        return torch.softmax(self.fc(x), dim=-1)  # 计算专家权重（概率分布）

# 定义稠密 MoE（Dense MoE）：所有专家都参与计算（1 个分诊台 + 4 位专家，人人都要算一遍）
class DenseMoE(nn.Module):
    def __init__(self, input_dim, output_dim, num_experts):
        super().__init__()
        self.gating_network = GatingNetwork(input_dim, num_experts)
        self.experts = nn.ModuleList([Expert(input_dim, output_dim) for _ in range(num_experts)])

    def forward(self, x):
        gate_outputs = self.gating_network(x)  # 计算每个专家的权重
        expert_outputs = torch.stack([expert(x) for expert in self.experts], dim=-1)  # 获取所有专家的输出
        return torch.sum(gate_outputs.unsqueeze(-1) * expert_outputs, dim=-1)  # 加权求和

# 训练数据模拟（用户咨询）
# 这里用简单的数值向量代表不同类型的问题
# 8 列特征规则：每类业务占相邻 2 列（产品咨询=第1-2列，技术支持=第3-4列，订单管理=第5-6列，售后服务=第7-8列）
X_train = torch.tensor([
    [1, 1, 0, 0, 0, 0, 0, 0],  # 产品咨询
    [0, 0, 1, 1, 0, 0, 0, 0],  # 技术支持
    [0, 0, 0, 0, 1, 1, 0, 0],  # 订单管理
    [0, 0, 0, 0, 0, 0, 1, 1],  # 售后服务
    [1, 1, 1, 1, 0, 0, 0, 0],  # 可能是产品咨询+技术支持
    [0, 0, 1, 1, 1, 1, 0, 0],  # 技术支持+订单管理
    [0, 0, 0, 0, 1, 1, 1, 1],  # 订单管理+售后
], dtype=torch.float32)

# 训练标签（模拟专家回复）
Y_train = torch.tensor([
    [1, 0, 0, 0],  # 由产品专家负责
    [0, 1, 0, 0],  # 由技术专家负责
    [0, 0, 1, 0],  # 由订单专家负责
    [0, 0, 0, 1],  # 由售后专家负责
    [0.5, 0.5, 0, 0],  # 由产品专家+技术专家协同处理
    [0, 0.5, 0.5, 0],  # 技术支持+订单管理
    [0, 0, 0.5, 0.5],  # 订单管理+售后
], dtype=torch.float32)

# 定义模型
# input_dim=8（输入 8 列特征）变了，但 output_dim（答案维度）和 num_experts（专家数）不受影响
dense_model = DenseMoE(input_dim=8, output_dim=4, num_experts=4)

# 定义损失函数和优化器
criterion = nn.MSELoss()
optimizer = optim.Adam(dense_model.parameters(), lr=0.01)

# 训练模型
num_epochs = 1000
for epoch in range(num_epochs):
    optimizer.zero_grad()
    outputs = dense_model(X_train)
    loss = criterion(outputs, Y_train)
    loss.backward()
    optimizer.step()

    if epoch % 200 == 0:
        print(f"[DenseMoE] Epoch [{epoch}/{num_epochs}], Loss: {loss.item():.4f}")

# 测试数据（新的用户咨询，同样 8 列，规则与 X_train 一致）
X_test = torch.tensor([
    [0.8, 0.8, 0.2, 0.2, 0, 0, 0, 0],  # 主要是产品咨询，但涉及一点技术问题
    [0, 0, 0.5, 0.5, 0.5, 0.5, 0, 0],  # 技术支持和订单管理
    [0, 0, 0, 0, 0.2, 0.2, 0.8, 0.8],  # 主要是售后问题，但包含订单相关
], dtype=torch.float32)


# 运行模型，获取专家选择结果
test_outputs = dense_model(X_test)
print("\n=== 稠密 MoE 测试结果（4 位专家全部参与计算） ===")
print(test_outputs)

# ================== 稀疏 MoE（Sparse MoE）：只激活 Top-K 位专家 ==================
# 与稠密 MoE 的唯一区别：门控只挑话语权最大的 K 位专家干活，
# 没被选中的专家完全不算 → 省算力（大模型里专家成百上千，省的是天文数字）
class SparseMoE(nn.Module):
    def __init__(self, input_dim, output_dim, num_experts, top_k):
        super(SparseMoE, self).__init__()
        self.output_dim = output_dim
        self.top_k = top_k
        self.gating_network = GatingNetwork(input_dim, num_experts)   # 门控与稠密版完全相同
        self.experts = nn.ModuleList([Expert(input_dim, output_dim) for _ in range(num_experts)])

    def forward(self, x):
        # ① 门控打分 + softmax（与稠密版相同）: (batch, num_experts)
        gate_weights = self.gating_network(x)

        # ② 稀疏的关键：只挑话语权最大的 Top-K 位专家
        topk_weights, topk_indices = torch.topk(gate_weights, self.top_k, dim=-1)  # (batch, top_k)
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)       # 重归一化，和为 1

        # ③ 只让被选中的专家计算，没被选中的直接跳过
        final_output = torch.zeros(x.size(0), self.output_dim, dtype=x.dtype, device=x.device)
        for i, expert in enumerate(self.experts):
            mask = (topk_indices == i)                         # (batch, top_k)：哪些样本选中了专家 i
            rows = mask.any(dim=1).nonzero(as_tuple=True)[0]   # 选中专家 i 的样本行号
            if rows.numel() == 0:
                continue                                       # 没人选它 → 整位专家跳过（省下的算力）
            # 这些样本分给专家 i 的权重（在 top_k 个里找到值为 i 的那个位置的权重）
            w = (topk_weights * mask).sum(dim=1)[rows].unsqueeze(1)   # (n_i, 1)
            # 只对选中的样本做前向计算：专家 i 的 forward 只跑 n_i 次，而不是 batch 次
            contribution = torch.zeros_like(final_output)
            contribution[rows] = expert(x[rows]) * w
            final_output = final_output + contribution
        return final_output

# 训练稀疏 MoE（同一份数据，直接对比）
sparse_model = SparseMoE(input_dim=8, output_dim=4, num_experts=4, top_k=2)  # 4 选 2

sparse_criterion = nn.MSELoss()
sparse_optimizer = optim.Adam(sparse_model.parameters(), lr=0.01)

for epoch in range(num_epochs):
    sparse_optimizer.zero_grad()
    sparse_outputs = sparse_model(X_train)
    sparse_loss = sparse_criterion(sparse_outputs, Y_train)
    sparse_loss.backward()
    sparse_optimizer.step()

    if epoch % 200 == 0:
        print(f"[SparseMoE] Epoch [{epoch}/{num_epochs}], Loss: {sparse_loss.item():.4f}")

sparse_test_outputs = sparse_model(X_test)
print("\n=== 稀疏 MoE 测试结果（每个样本只算 Top-K=2 位专家） ===")
print(sparse_test_outputs)

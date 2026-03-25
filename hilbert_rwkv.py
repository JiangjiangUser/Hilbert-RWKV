import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.layers import DropPath, to_2tuple, trunc_normal_
from einops import rearrange, repeat
import math
from BSM_FS import FS_BSM
from hilbert_cache import get_hilbert_indices_cached, get_inverse_hilbert_indices_cached
from thop import profile
# =========================================================================
# 1. CUDA WKV 算子 (带 PyTorch Fallback)
# =========================================================================
try:
    from torch.utils.cpp_extension import load
    from cuda import wkv
    cuda_available = True
except ImportError:
    print("Warning: RWKV CUDA kernel not found. Using slow PyTorch fallback.")
    cuda_available = False
    wkv = None

T_MAX = 512 * 64  # Max resolution flattened
HILBERT_MODES = [('left_up', 'right_down'), ('right_up', 'left_down'), ('right_down', 'left_up'), ('left_down', 'right_up')]
#HILBERT_MODES = [('left_up', 'right_down'), ('right_down', 'left_up')('right_up', 'left_down'), ('left_down', 'right_up')]

class WKV(torch.autograd.Function):
    @staticmethod
    def forward(ctx, B, T, C, w, u, k, v):
        ctx.B = B
        ctx.T = T
        ctx.C = C
        assert T <= T_MAX
        assert B * C % min(C, 1024) == 0

        half_mode = (w.dtype == torch.half)
        bf_mode = (w.dtype == torch.bfloat16)
        ctx.save_for_backward(w, u, k, v)
        w = w.float().contiguous()
        u = u.float().contiguous()
        k = k.float().contiguous()
        v = v.float().contiguous()
        y = torch.empty((B, T, C), device='cuda', memory_format=torch.contiguous_format)
        wkv.forward(B, T, C, w, u, k, v, y)
        if half_mode:
            y = y.half()
        elif bf_mode:
            y = y.bfloat16()
        return y

    @staticmethod
    def backward(ctx, gy):
        B = ctx.B
        T = ctx.T
        C = ctx.C
        assert T <= T_MAX
        assert B * C % min(C, 1024) == 0
        w, u, k, v = ctx.saved_tensors
        gw = torch.zeros((B, C), device='cuda').contiguous()
        gu = torch.zeros((B, C), device='cuda').contiguous()
        gk = torch.zeros((B, T, C), device='cuda').contiguous()
        gv = torch.zeros((B, T, C), device='cuda').contiguous()
        half_mode = (w.dtype == torch.half)
        bf_mode = (w.dtype == torch.bfloat16)
        wkv.backward(B, T, C,
                     w.float().contiguous(),
                     u.float().contiguous(),
                     k.float().contiguous(),
                     v.float().contiguous(),
                     gy.float().contiguous(),
                     gw, gu, gk, gv)
        if half_mode:
            gw = torch.sum(gw.half(), dim=0)
            gu = torch.sum(gu.half(), dim=0)
            return (None, None, None, gw.half(), gu.half(), gk.half(), gv.half())
        elif bf_mode:
            gw = torch.sum(gw.bfloat16(), dim=0)
            gu = torch.sum(gu.bfloat16(), dim=0)
            return (None, None, None, gw.bfloat16(), gu.bfloat16(), gk.bfloat16(), gv.bfloat16())
        else:
            gw = torch.sum(gw, dim=0)
            gu = torch.sum(gu, dim=0)
            return (None, None, None, gw, gu, gk, gv)


def RUN_CUDA(B, T, C, w, u, k, v):
    return WKV.apply(B, T, C, w.cuda(), u.cuda(), k.cuda(), v.cuda())


class CircularFusionShift(nn.Module):
    def __init__(self, dim, num_points_r1=8, num_points_r2=16, padding_mode='reflection'):
        """
        真正的圆形卷积融合移位模块 (True Circular Fusion Shift)
        
        :param dim: 输入通道数
        :param num_points_r1: 半径 R=1 的采样点数
        :param num_points_r2: 半径 R=2 的采样点数
        :param padding_mode: 边界填充模式。
               推荐 'reflection' (镜像) 或 'zeros' (补零)。
               慎用 'circular' 除非处理的是全景图或周期性信号。
        """
        super().__init__()
        self.dim = dim
        self.num_points_r1 = num_points_r1
        self.num_points_r2 = num_points_r2
        self.padding_mode = padding_mode
        
        # 1. 融合系数 Alpha [Identity, Ring1, Ring2]
        # 策略: 初始状态近似 Identity，有利于深层网络梯度传播 (Zero-Init 思想)
        # 随着训练进行，模型会自动增大 Ring1/Ring2 的权重
        self.alpha = nn.Parameter(torch.tensor([0.6, 0.3, 0.1]), requires_grad=True)
        
        # 2. 环形空间权重 (共享通道，极度轻量)
        self.weight_r1 = nn.Parameter(torch.Tensor(1, dim, 1, num_points_r1)) 
        self.weight_r2 = nn.Parameter(torch.Tensor(1, dim, 1, num_points_r2))
        
        # 初始化: 使用 Kaiming 初始化空间权重，保证方差稳定
        nn.init.trunc_normal_(self.weight_r1, std=0.02)
        nn.init.trunc_normal_(self.weight_r2, std=0.02)        
        #nn.init.kaiming_normal_(self.weight_r1, mode='fan_out', nonlinearity='relu')
        #nn.init.kaiming_normal_(self.weight_r2, mode='fan_out', nonlinearity='relu')

        # 3. 预计算采样偏移量 (Buffer, 不更新)
        # R=1
        angles_r1 = torch.linspace(0, 2 * math.pi, num_points_r1 + 1)[:-1]
        self.register_buffer('offsets_r1', torch.stack([
            torch.cos(angles_r1), torch.sin(angles_r1)
        ], dim=-1))
        
        # R=2
        angles_r2 = torch.linspace(0, 2 * math.pi, num_points_r2 + 1)[:-1]
        self.register_buffer('offsets_r2', torch.stack([
            2.0 * torch.cos(angles_r2), 2.0 * torch.sin(angles_r2)
        ], dim=-1))

    def _get_sampling_grid(self, B, H, W, offsets, device):
        """
        生成采样网格 (优化版：防除零 + 标准化)
        """
        # 生成基础网格
        yy, xx = torch.meshgrid(
            torch.arange(H, device=device, dtype=torch.float32),
            torch.arange(W, device=device, dtype=torch.float32),
            indexing='ij'
        )
        base_grid = torch.stack([xx, yy], dim=-1).unsqueeze(0).unsqueeze(3) # (1, H, W, 1, 2)
        
        # 叠加偏移量
        offsets_expanded = offsets.view(1, 1, 1, -1, 2)
        sampling_coords = base_grid + offsets_expanded
        
        # 归一化到 [-1, 1]
        # 修复除零风险：当特征图仅为 1x1 时 (虽然少见但为了健壮性)
        w_denom = max(W - 1, 1e-5)
        h_denom = max(H - 1, 1e-5)
        
        sampling_coords[..., 0] = 2.0 * sampling_coords[..., 0] / w_denom - 1.0
        sampling_coords[..., 1] = 2.0 * sampling_coords[..., 1] / h_denom - 1.0
        
        return sampling_coords.expand(B, -1, -1, -1, -1)

    def forward(self, x):
        # 输入: (B, C, H, W)
        B, C, H, W = x.shape
        device = x.device
        identity = x

        # ---------------- R=1 采样与聚合 ----------------
        grid_r1 = self._get_sampling_grid(B, H, W, self.offsets_r1, device)
        # Grid Sample 需要将采样点维度展平到 W 或 H 中
        grid_r1_flat = grid_r1.view(B, H, W * self.num_points_r1, 2)
        
        sampled_r1 = F.grid_sample(
            x, grid_r1_flat, 
            mode='bilinear', 
            padding_mode=self.padding_mode, # 推荐 reflection
            align_corners=True
        )
        # 恢复维度: (B, C, H, W, N1)
        sampled_r1 = sampled_r1.view(B, C, H, W, self.num_points_r1)
        
        # 加权求和 (Depthwise-like): sum(sample * weight)
        feat_r1 = (sampled_r1 * self.weight_r1.unsqueeze(2)).sum(dim=-1)

        # ---------------- R=2 采样与聚合 ----------------
        grid_r2 = self._get_sampling_grid(B, H, W, self.offsets_r2, device)
        grid_r2_flat = grid_r2.view(B, H, W * self.num_points_r2, 2)
        
        sampled_r2 = F.grid_sample(
            x, grid_r2_flat, 
            mode='bilinear', 
            padding_mode=self.padding_mode, 
            align_corners=True
        )
        sampled_r2 = sampled_r2.view(B, C, H, W, self.num_points_r2)
        feat_r2 = (sampled_r2 * self.weight_r2.unsqueeze(2)).sum(dim=-1)

        # ---------------- Multi-Scale Fusion ----------------
        # 动态融合：Identity + Ring1 + Ring2
        out = (self.alpha[0] * identity + 
               self.alpha[1] * feat_r1 + 
               self.alpha[2] * feat_r2)
        
        # 输出: (B, C, H, W)，保持和输入一致，方便插入任何 Block
        return out


class HilbertMultiScaleFusion(nn.Module):
    def __init__(self, dim, alpha_init=[0.6, 0.2, 0.1, 0.1]):
        """
        分形感知 1D 多尺度融合模块 (Fractal-Aware 1D Multi-Scale Fusion)
        专门设计用于处理 Hilbert 扫描后的序列。
        
        Args:
            dim: 输入通道数
            alpha_init: 融合权重初始化 [Identity, Branch1, Branch2, Branch3]
        """
        super().__init__()
        self.dim = dim
        
        # 1. 融合权重 (可学习)
        # 0: Identity (原始 Hilbert 序列)
        # 1: Local (k=3, d=1) - 捕捉紧密邻居
        # 2: Context (k=3, d=4) - 捕捉稍远的分形结构
        # 3: Fractal (k=3, d=16) - 捕捉跨象限的依赖
        self.alpha = nn.Parameter(torch.tensor(alpha_init), requires_grad=True)
        
        # 2. 多尺度 1D 卷积 (Depthwise, 极度轻量)
        # 保持 padding = (k-1) * d / 2，确保序列长度不变 (Same Padding)
        # Dilation 1: 紧密邻居
        d1 = 1
        p1 = (3 - 1) * d1 // 2
        self.conv_local = nn.Conv1d(dim, dim, 3, padding=p1, dilation=d1, groups=dim, bias=False)
    
        # Dilation 4: 对应 Hilbert 一阶子结构 (2x2 area)
        d2 = 4
        p2 = (3 - 1) * d2 // 2
        self.conv_context = nn.Conv1d(dim, dim, 3, padding=p2, dilation=d2, groups=dim, bias=False)
        
        # Dilation 16: 对应 Hilbert 二阶子结构 (4x4 area)
        # 注意：这提供了更广的感受野，同时因为是 Depthwise，计算量增加极少
        d3 = 16
        p3 = (3 - 1) * d3 // 2
        self.conv_fractal = nn.Conv1d(dim, dim, 3, padding=p3, dilation=d3, groups=dim, bias=False)

        # 3. 初始化 (ResNet Zero-Init 思想)
        # 让卷积分支初始输出接近 0，保证模块插入初期近似恒等映射
        for m in [self.conv_local, self.conv_context, self.conv_fractal]:
            nn.init.normal_(m.weight, mean=0.0, std=0.01)

        # 可选：LayerNorm (通常 Sequence 变换后加一个 Norm 会更稳，视情况开启)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        """
        x shape: [B, L, C] (Hilbert Ordered Sequence)
        """
        # Conv1d 需要输入 [B, C, L]
        x_in = x.transpose(1, 2) 
        
        # 计算三个分支
        feat_local = self.conv_local(x_in)
        feat_context = self.conv_context(x_in)
        feat_fractal = self.conv_fractal(x_in)
        
        # 融合 (在 [B, C, L] 维度进行以利用广播机制)
        # out = a0*x + a1*local + a2*context + a3*fractal
        x_out = (self.alpha[0] * x_in + 
                 self.alpha[1] * feat_local + 
                 self.alpha[2] * feat_context + 
                 self.alpha[3] * feat_fractal)
        
        # 转回 [B, L, C]
        x_out = x_out.transpose(1, 2)
        
        # 残差连接 + Norm (可选，这里直接返回融合结果，因为内部已经含有了 Identity 分支)
        return self.norm(x_out)

class Edge_Aware_Anisotropic_Diffusion_Smoother(nn.Module):
    def __init__(self, dim):
        super().__init__()
        
        # 1. 边缘检测器 (Edge Detector)
        # 它可以是一个固定的 Sobel 算子，也可以是一个可学习的卷积
        # 这里用可学习的 3x3 卷积来捕捉特征图的梯度/边界
        self.edge_detector = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=5, padding=2, groups=dim, bias=False),
            nn.InstanceNorm2d(dim), # 使用 IN 归一化，对单张图的对比度更敏感
            nn.Sigmoid() # 输出 0~1 的边缘概率图 (1=边缘, 0=平坦)
        )
        
        # 2. 平滑核 (Smoothing Kernel)
        # 类似于高斯模糊，用于生成"去噪后"的特征
        self.smoother = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=False)
        
        # 初始化平滑核为近似均值滤波 (1/9) 或高斯滤波，保证初始状态有平滑效果
        nn.init.constant_(self.smoother.weight, 1.0 / 9.0)

        # 3. 增强系数 (Enhancement Scale)
        # 可学习参数，决定给边缘加多少锐化
        self.edge_boost = nn.Parameter(torch.zeros(1, dim, 1, 1))

    def forward(self, x, H, W):
        # x: [B, L, C] -> 需要先变成 2D 图片
        B, L, C = x.shape
        x = x.transpose(1, 2).reshape(B, C, H, W)
        
        # --- 核心逻辑 ---
        
        # 1. 计算边缘图 (Edge Map)
        # edge_prob: 接近 1 表示是边界，接近 0 表示是平坦区域/伪影区域
        edge_prob = self.edge_detector(x)
        
        # 2. 计算平滑后的特征 (Smoothed Feature)
        smoothed_feat = self.smoother(x)
        
        # 3. 计算高频细节 (High Frequency) = 原图 - 平滑图
        high_freq = x - smoothed_feat
        
        # --- 智能融合 (Smart Fusion) ---
        
        # A. 在平坦区域 (1 - edge_prob)：我们需要消除伪影
        # 使用平滑后的特征替代原特征
        # B. 在边缘区域 (edge_prob)：我们需要保留甚至增强
        # 保留原特征，并叠加 extra 高频信息
        
        # 公式推导：
        # Out = (Flat_Mask * Smoothed) + (Edge_Mask * (Original + Boost * High_Freq))
        
        flat_mask = 1.0 - edge_prob
        
        out = (flat_mask * smoothed_feat) + (edge_prob * (x + self.edge_boost * high_freq))
        
        # 变回 [B, L, C]
        out = out.flatten(2).transpose(1, 2)
        return out

class VRWKV_SpatialMix(nn.Module):
    def __init__(self, n_embd, scan_schemes, key_norm=False):
        super().__init__()
        self.n_embd = n_embd
        self.device = None
        self.recurrence = 2 
        self.scan_schemes = scan_schemes
        self.cf_shift = CircularFusionShift(n_embd)

        self.hilbert_fusion_global = HilbertMultiScaleFusion(n_embd) 
        self.hilbert_fusion_local = HilbertMultiScaleFusion(n_embd)
        self.hilbert_fusion_final = HilbertMultiScaleFusion(n_embd)

        self.key = nn.Linear(n_embd, n_embd, bias=False)
        self.value = nn.Linear(n_embd, n_embd, bias=False)
        self.receptance = nn.Linear(n_embd, n_embd, bias=False)
        self.output = nn.Linear(n_embd, n_embd, bias=False)
        if key_norm:
            self.key_norm = nn.LayerNorm(n_embd)
        else:
            self.key_norm = None

        self.spatial_decay = nn.Parameter(torch.randn(self.n_embd))
        self.spatial_first = nn.Parameter(torch.randn(self.n_embd))
        # 1. 定义两套 Decay (Learnable)
        # Global Decay: 初始化为接近 0 (-5 ~ -3 in exp space)，长记忆
        self.spatial_decay_global = nn.Parameter(torch.zeros(n_embd)) 
        # Local Decay: 初始化为较大 (-2 ~ 0 in exp space)，短记忆/高频
        self.spatial_decay_local = nn.Parameter(torch.zeros(n_embd)) 
        
        # 对应的初始状态 Bonus
        self.spatial_first_global = nn.Parameter(torch.randn(n_embd))
        self.spatial_first_local = nn.Parameter(torch.randn(n_embd))

        # 2. 互惠注入门控 (Mutual Injection Gates)
        # 用轻量级 Linear 将 Stream A 的信息注入 Stream B
        self.gate_global_to_local = nn.Linear(n_embd, n_embd, bias=False)
        self.gate_local_to_global = nn.Linear(n_embd, n_embd, bias=False)
        
        # 初始化 Decay 的技巧 (关键！)
        # Global 偏向长距离: decay small -> e^w close to 1
        nn.init.uniform_(self.spatial_decay_global, -6, -4) 
        # Local 偏向短距离: decay large -> e^w close to 0
        nn.init.uniform_(self.spatial_decay_local, -2, -0.5) 
        
        # 融合层
        self.fusion = nn.Linear(n_embd * 2, n_embd, bias=False)
    
    def get_hilbert_indices(self, h, w, start='left_up'):
        return get_hilbert_indices_cached(h, w, start=start, device=self.device)

    def get_inverse_hilbetr_indices(self, h, w, start='left_up'):
        return get_inverse_hilbert_indices_cached(h, w, start=start, device=self.device)

    def restore_original_order(self, x_hilbert, h, w, start='left_up'):
        B, T, C = x_hilbert.size()
        assert T == h * w
        inverse_hilbert_order = self.get_inverse_hilbetr_indices(h, w, start=start)
        x_hilbert = x_hilbert[:, inverse_hilbert_order, :]
        return x_hilbert

    def jit_func(self, x, resolution, start):
        h, w = resolution
        hilbert_order = self.get_hilbert_indices(h, w, start)

        x = rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)
        x = self.cf_shift(x) 
        x = rearrange(x, 'b c h w -> b (h w) c')

        x = x[:, hilbert_order, :]

        k = self.key(x)
        v = self.value(x)
        k_global = self.hilbert_fusion_global(k)
        v_global = self.hilbert_fusion_global(v)

        r = self.receptance(x)
        sr = torch.sigmoid(r)
        #sr = self.restore_original_order(sr, h, w, start=start)
        return sr, k, v, k_global, v_global, hilbert_order


    def forward(self, x, resolution):
        B, T, C = x.size() # x is flattened [B, L, C]
        h, w = resolution
        self.device = x.device
        
        selected_scheme1 = self.scan_schemes[0]
        selected_scheme2 = self.scan_schemes[1]
        sr, k, v, k_global, v_global, hilbert_order1 = self.jit_func(x, resolution, selected_scheme1)

        # 创新核心：双流并行互惠处理 (Parallel Mutual Processing)
        # --- Stream A: Global / Structural (Left-Up Scan) ---
        # 保持 k_global, v_global 的当前顺序 (Assuming jit_func output is standard hilbert)
        # 使用 Global Decay
        out_global = RUN_CUDA(B, T, C, self.spatial_decay_global.exp().neg() / T, self.spatial_first_global / T, k_global, v_global)
        # --- Stream B: Local / Textural (Right-Down Scan) ---
        # 1. 重排 K, V 到 Right-Down 顺序
        # 先还原回 2D 再 gather (或者如果 cache 里的 index 是针对 flatten 序列的直接 gather)
        hilbert_order2 = self.get_hilbert_indices(h, w, start=selected_scheme2)
        k_local = k[:, hilbert_order2, :]
        v_local = v[:, hilbert_order2, :]
        k_local = self.hilbert_fusion_local(k_local)
        v_local = self.hilbert_fusion_local(v_local)
        
        # 2. 运行 CUDA (High Decay)
        out_local = RUN_CUDA(B, T, C, self.spatial_decay_local.exp().neg() / T, self.spatial_first_local / T, k_local, v_local)
        
        # 阶段 2: 互惠注入与二次精修 (Mutual Injection & Refinement)
        # 此时我们有了 out_global (结构) 和 out_local (纹理)，且它们已经对齐了
        # 1. 交叉注入 (Cross Injection)
        # 结构流吸收纹理细节，纹理流吸收结构约束
        inject_to_global = torch.sigmoid(self.gate_local_to_global(out_local)) * out_local
        inject_to_local  = torch.sigmoid(self.gate_global_to_local(out_global)) * out_global
        #执行互惠注入
        v_refined_global = v_global + inject_to_global
        v_refined_local  = v_local + inject_to_local # 或者用 v_local (reordered)
        
        # 2. 二次扫描 (Refinement Pass)
        # 我们可以选择只跑一次融合后的，或者再跑两路。
        # 为了效率和性能平衡，建议：将两者融合后的 V 再跑一次主扫描
        
        v_final_input = self.fusion(torch.cat([v_refined_global, v_refined_local], dim=-1))
        v_final_input = self.hilbert_fusion_final(v_final_input)
        
        # 最终扫描：使用一个折中的 decay 或者 learnable decay
        # 这里复用 Global Decay 保证输出平滑，或者定义第三组 Decay
        x = RUN_CUDA(B, T, C, self.spatial_decay.exp().neg() / T, self.spatial_first / T, k_global, v_final_input)
        #x = self.restore_original_order(x, h, w, start=selected_scheme1) 
        # 后处理
        if self.key_norm is not None:
            x = self.key_norm(x)
        x = sr * x
        x = self.output(x)
        return x

class VRWKV_ChannelMix(nn.Module):
    def __init__(self, n_embd, key_norm=False):
        super().__init__()
        self.cf_shift = CircularFusionShift(n_embd)
        if key_norm:
            self.key_norm = nn.LayerNorm(n_embd * 4)
        else:
            self.key_norm = None
        self.key = nn.Linear(n_embd, n_embd * 4, bias=False)
        self.value = nn.Linear(n_embd * 4, n_embd, bias=False)
        self.receptance = nn.Linear(n_embd, n_embd, bias=False)

    def forward(self, x, resolution):
        # x: [B, L, C]
        h, w = resolution
        x = rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)
        x = self.cf_shift(x) 
        x = rearrange(x, 'b c h w -> b (h w) c')
        k = self.key(x)
        #k = torch.square(torch.relu(k))
        k = torch.square(F.gelu(k))
        if self.key_norm is not None:
            k = self.key_norm(k)
        kv = self.value(k)
        x = torch.sigmoid(self.receptance(x)) * kv
        return x

class ECA_Layer(nn.Module):
    """
    ECA 模块: 高效通道注意力
    相比 SE 模块，它避免了降维，且参数极少。
    """
    def __init__(self, channel, k_size=3):
        super(ECA_Layer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        # 动态计算 kernel size，或者固定为 3
        # k_size = int(abs((math.log(channel, 2) + 1) / 2))
        # if k_size % 2 == 0: k_size += 1
        self.conv = nn.Conv1d(1, 1, kernel_size=k_size, padding=(k_size - 1) // 2, bias=False) 
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x: [B, C, H, W]
        y = self.avg_pool(x) # [B, C, 1, 1]
        
        # 变换维度以适配 1D Conv: [B, 1, C]
        y = self.conv(y.squeeze(-1).transpose(-1, -2)).transpose(-1, -2).unsqueeze(-1)
        y = self.sigmoid(y)
        
        return x * y.expand_as(x)

class PreConv(nn.Module):
    """
    单个 MBConv 单元: 
    1x1 Expand -> 3x3 DWConv -> ECA -> 1x1 Project
    """
    def __init__(self, dim, kernel_size=3, expand_ratio=4):
        super().__init__()
        self.dim = dim
        hidden_dim = int(dim * expand_ratio)
        
        # 1. 升维 (1x1 Pointwise)
        self.proj_1 = nn.Conv2d(dim, hidden_dim, kernel_size=1, bias=False)
        self.norm_1 = nn.GroupNorm(8, hidden_dim) # 或 BN
        self.act = nn.GELU() # 或 SiLU
        
        # 2. 空间特征提取 (3x3 Depthwise)
        self.dw_conv = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=kernel_size, 
                                 padding=kernel_size//2, groups=hidden_dim, bias=False)
        self.norm_2 = nn.GroupNorm(8, hidden_dim)
        
        # 3. 注意力 (ECA) - 放在高维空间效果更好
        self.eca = ECA_Layer(hidden_dim)
        
        # 4. 降维投影 (1x1 Pointwise)
        self.proj_2 = nn.Conv2d(hidden_dim, dim, kernel_size=1, bias=False)
        self.norm_3 = nn.GroupNorm(8, dim)

    def forward(self, x):
        shortcut = x
 
        x = self.proj_1(x)
        x = self.norm_1(x)
        x = self.act(x)

        x = self.dw_conv(x)
        x = self.norm_2(x)
        x = self.act(x)

        x = self.eca(x)
        
        x = self.proj_2(x)
        x = self.norm_3(x)
        
        return x + shortcut

class Double_PreConv(nn.Module):
    def __init__(self, dim, kernel_size=3, expand_ratio=4):
        super().__init__()
        # 堆叠两层，第一层负责剧烈变化，第二层负责平滑精修
        self.layer1 = PreConv(dim, kernel_size=kernel_size, expand_ratio=expand_ratio)
        self.layer2 = PreConv(dim, kernel_size=kernel_size, expand_ratio=expand_ratio)
        
    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        return x

class CNNBlock(nn.Module):
    def __init__(self, dim, drop_path=0., norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm_local = norm_layer(dim)
        self.pre_conv = Double_PreConv(dim, kernel_size=3)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()  

    def forward(self, x, H, W):
        
        B, N, C = x.size()
        resolution = [H, W]
        
        shortcut_local = x
        x_local = self.norm_local(x)
        x_local = x_local.transpose(1, 2).view(B, C, H, W)
        x_local = self.pre_conv(x_local)
        x_local = x_local.flatten(2).transpose(1, 2)
        x = shortcut_local + self.drop_path(x_local)
        return x

class Block(nn.Module):
    def __init__(self, dim, layer_id, drop_path=0., norm_layer=nn.LayerNorm):
        super().__init__()
        index = layer_id % len(HILBERT_MODES)
        self.norm1 = norm_layer(dim)
        self.attn = VRWKV_SpatialMix(n_embd=dim, scan_schemes = HILBERT_MODES[index])
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()  
        self.norm2 = norm_layer(dim)
        self.ffn = VRWKV_ChannelMix(n_embd=dim)


    def forward(self, x, H, W):
        
        B, N, C = x.size()
        resolution = [H, W]

        x = x + self.drop_path(self.attn(self.norm1(x), resolution))
        x = x + self.drop_path(self.ffn(self.norm2(x), resolution))
        return x

class PatchMerging(nn.Module):
    def __init__(self, dim_in, dim_out, stride=2):
        super().__init__()
        self.stride = stride
        self.norm = nn.LayerNorm(dim_in)
        self.conv = nn.Sequential(
            nn.Conv2d(dim_in, dim_out, kernel_size=2*stride-1, padding=stride-1, stride=stride),)

    def forward(self, x, H, W):
        B, N, C = x.shape
        x = self.norm(x)
        x = x.transpose(1, 2).reshape(B, C, H, W)
        x = self.conv(x)
        H, W = math.ceil(H / self.stride), math.ceil(W / self.stride)
        x = x.reshape(B, -1, H * W).transpose(1, 2)
        return x, H, W

class Stem(nn.Module):
    def __init__(self, img_size=512, in_chans=3, dim=64):
        super().__init__()
        img_size = to_2tuple(img_size)
        self.img_size = img_size

        self.num_patches = img_size[0] // 8 * img_size[1] // 8

        self.common_conv = nn.Sequential(
            nn.Conv2d(in_chans, 8, 3, stride=2, padding=1),
            nn.GroupNorm(num_groups=4, num_channels=8), # 8通道分4组
            nn.GELU(),
        )       
        self.outer_convs = nn.Sequential(
            # Layer 2: 16 channels
            nn.Conv2d(8, 16, 3, stride=2, padding=1),
            nn.GroupNorm(num_groups=8, num_channels=16), # 16通道分8组
            nn.GELU(),
            
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.GroupNorm(num_groups=8, num_channels=32), # 32通道分8组
            nn.GELU(),

            nn.Conv2d(32, dim, 3, stride=1, padding=1),
            nn.GroupNorm(num_groups=8, num_channels=dim), # dim通道分8组
            nn.GELU(),
        )

    def forward(self, x):
        B, C, H, W = x.shape

        x = self.common_conv(x)

        H, W = H // 8, W // 8

        x = self.outer_convs(x)
        x = x.permute(0, 2, 3, 1).reshape(B, H * W, -1)

        return x, (H, W)

class Stage(nn.Module):
    def __init__(self, num_blocks, dim, drop_path=0., norm_layer=nn.LayerNorm):
        super().__init__()
        blocks = []
        drop_path = drop_path if isinstance(drop_path, list) else [drop_path] * num_blocks

        for j in range(num_blocks):
            blocks.append(Block(dim, layer_id=j , drop_path=drop_path[j], norm_layer=norm_layer))

        self.blocks = nn.ModuleList(blocks)
        self.ea_ads = Edge_Aware_Anisotropic_Diffusion_Smoother(dim)

    def forward(self, x, H, W):
        for blk in self.blocks:
            x = blk(x, H, W)
        #x = self.ea_ads(x, H, W)
        return x

class UpsampleBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(UpsampleBlock, self).__init__()
        self.transposed_conv = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size=2, stride=2, padding=0
        )
        self.group_norm1 = nn.GroupNorm(num_groups=8, num_channels=out_channels)

        self.gelu1 = nn.GELU()
        self.conv = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1
        )
        self.group_norm2 = nn.GroupNorm(num_groups=8, num_channels=out_channels)
        self.gelu2 = nn.GELU()

    def forward(self, x):
        x = self.transposed_conv(x)
        x = self.group_norm1(x)
        x = self.gelu1(x)
        x = self.conv(x)
        x = self.group_norm2(x)
        x = self.gelu2(x)
        return x

class Pyramid_enc(nn.Module):
    def __init__(self, img_size=512, dims=None, in_chans=3, drop_path_rate=0., norm_layer=nn.LayerNorm):
        super().__init__()
        depths = [2, 4, 9, 2]
        cnn_depths = [1, 1, 1, 1] 
        drop_path_rates = 0.1  
        cnn_dpr = [x.item() for x in torch.linspace(0, drop_path_rates, sum(cnn_depths))]
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        self.patch_embed = Stem(img_size=img_size, in_chans=in_chans, dim=dims[0])
        depth = 0
        self.merges = nn.ModuleList([])
        self.cnnblocks = nn.ModuleList([])
        self.stages = nn.ModuleList([])
        for i in range(4):
            if i > 0:
                self.merges.append(PatchMerging(dims[i-1], dims[i]))
            current_drop_path = cnn_dpr[sum(cnn_depths[:i])]
            self.cnnblocks.append(CNNBlock(dims[i], drop_path=current_drop_path))
            self.stages.append(Stage(depths[i], dim=dims[i],drop_path=dpr[depth:depth + depths[i]], norm_layer=norm_layer))
            depth += depths[i]

        self.up_blocks = nn.ModuleList([])
        for i in range(4):
            self.up_blocks.append(UpsampleBlock(dims[i], dims[i]))

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        if isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'outer_pos', 'inner_pos'}

    def forward_features(self, x):
        x, (H, W) = self.patch_embed(x)
        outputs = []

        for i in range(4):
            if i > 0:
                x, H, W = self.merges[i - 1](x, H, W)
            x = self.cnnblocks[i](x, H, W)
            x = self.stages[i](x, H, W)
            b, l, m = x.shape
            mid_out = x.reshape(b, int(math.sqrt(l)), int(math.sqrt(l)), m).permute(0, 3, 1, 2)
            mid_out = self.up_blocks[i](mid_out)
            outputs.append(mid_out)
        return outputs

    def forward(self, x):
        x = self.forward_features(x)
        return x

class Decoder_CNN(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.proj = nn.Identity()
        if in_channels != out_channels:
            self.proj = nn.Conv2d(in_channels, out_channels, 1)

        self.conv1 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.norm1 = nn.GroupNorm(8, out_channels) # 推荐 GN
        self.gelu = nn.GELU()
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, out_channels)

    def forward(self, x):
        x = self.proj(x)
        identity = x
        out = self.gelu(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        return self.gelu(out + identity) # Residual Connection
'''
class Decoder_CNN(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(Decoder_CNN, self).__init__()
        self.conv_bn_gelu = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1), nn.BatchNorm2d(out_channels),
            nn.GELU()
            )

    def forward(self, x):
        x = self.conv_bn_gelu(x)
        return x
'''


class Hilbert_RWKV(nn.Module):
    def __init__(self, channels, num_classes=2, img_size=512, in_chans=3):
        super(Hilbert_RWKV, self).__init__()

        self.backbone = Pyramid_enc(img_size=img_size, dims=channels, in_chans=in_chans)
        channels_reversed = channels[::-1]
        self.fs_bsm3 = FS_BSM(encode_channels=channels_reversed, target_channels=channels[2])
        self.fs_bsm2 = FS_BSM(encode_channels=channels_reversed, target_channels=channels[1])
        self.fs_bsm1 = FS_BSM(encode_channels=channels_reversed, target_channels=channels[0])
        self.head = nn.Sequential(nn.Upsample(scale_factor=4, mode='bilinear', align_corners=True), nn.Conv2d(channels[0], num_classes, kernel_size=1, bias=False))
        self.de_cnn3 = Decoder_CNN(channels[2], channels[2])
        self.de_cnn2 = Decoder_CNN(channels[1], channels[1])
        self.de_cnn1 = Decoder_CNN(channels[0], channels[0])

    def forward(self, x):
        outputs = self.backbone(x)
        t1, t2, t3, t4 = outputs[0], outputs[1], outputs[2], outputs[3]
        d3 = self.de_cnn3(self.fs_bsm3(t3, t4, outputs))
        d2 = self.de_cnn2(self.fs_bsm2(t2, d3, outputs))
        d1 = self.de_cnn1(self.fs_bsm1(t1, d2, outputs))
        d0 = self.head(d1)
        out = d0
        return out

if __name__ == "__main__":
    # 创建一个形状为 [batch_size, channels, height, width] 的虚拟输入张量
    input = torch.randn(1, 3, 512, 512)
    print(f"初始输入形状: {input.shape}")

    # 初始化模块
    model = Hilbert_RWKV(channels=[64, 128, 256, 512], num_classes=2, img_size=512, in_chans=3)
    model = model.cuda()  # 移到默认GPU（cuda:0）

    input = input.cuda()

    flops, params_thop = profile(model, inputs=(input, ), verbose=False)
    
    print(f"FLOPs: {flops / 1e9:.2f} G")
    # 前向传播
    output = model(input)
    # 打印出输出张量的形状，它将与输入形状相匹配。
    print(f"最终输出形状: {output.shape}")
    print(f"Params: {sum(p.numel() for p in model.parameters())/1e6:.2f} M")


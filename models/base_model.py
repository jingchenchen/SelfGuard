import torch
import torch.nn as nn
import torch.nn.functional as F

class BinaryClassifier(nn.Module):
    def __init__(self, input_dim=1536, hidden_dim=256):
        super().__init__()
        
        self.model = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )
    
    def forward(self, text_embed, image_embed):
        
        combined = torch.cat([text_embed, image_embed], dim=1)
        
        return self.model(combined)

class Autoencoder(nn.Module):
    def __init__(self, input_dim, latent_dim=64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128), nn.ReLU(),
            nn.Linear(128, latent_dim), nn.ReLU()
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128), nn.ReLU(),
            nn.Linear(128, input_dim)
        )
    def forward(self, x):
        return self.decoder(self.encoder(x))

class MultiClassClassifier(nn.Module):
    def __init__(self, input_dim=520, hidden_dim=256, num_classes=13):
        super().__init__()
        
        self.model = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, num_classes)
        )
    
    def forward(self, input_embed):
        
        return self.model(input_embed)

class KLDivergence(nn.Module):
    def __init__(self):
        super(KLDivergence, self).__init__()

    def forward(self, logits, prob,scale):
        length = (prob.sum(-1) > 0.001).sum()

        logits = logits/scale
        pred_prob = torch.softmax(logits, -1)
        loss = -prob * torch.log(pred_prob)
        loss = torch.sum(loss, -1)
        loss = torch.sum(loss) / length
        return loss

class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, dropout_rate=0.2):
        super(MLP, self).__init__()
        
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),  # 改动1: 比BatchNorm更适合MLP，训练更稳定
            nn.GELU(),                 # 改动2: 比ReLU表达能力更强，不丢失负值信息
            nn.Dropout(dropout_rate),  # 改动3: 防止死记硬背，提升在未知数据上的表现
            nn.Linear(hidden_dim, output_dim)
        )
        
        # 残差映射 (保持不变)
        self.residual = nn.Linear(input_dim, output_dim) if input_dim != output_dim else nn.Identity()
        
    def forward(self, x):
        # 极其简洁的前向传播：主路 + 残差 -> 归一化
        return F.normalize(self.net(x) + self.residual(x), p=2, dim=1)
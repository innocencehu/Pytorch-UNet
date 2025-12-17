""" Dual Encoder U-Net Model """

from .unet_parts import *


class DualEncoderUNet(nn.Module):
    def __init__(self, n_channels, n_classes, bilinear=False):
        super(DualEncoderUNet, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear

        # --- Encoder 1 (HE) ---
        self.inc1 = (DoubleConv(n_channels, 64))
        self.down1_1 = (Down(64, 128))
        self.down2_1 = (Down(128, 256))
        self.down3_1 = (Down(256, 512))
        factor = 2 if bilinear else 1
        self.down4_1 = (Down(512, 1024 // factor))

        # --- Encoder 2 (IHC) ---
        self.inc2 = (DoubleConv(n_channels, 64))
        self.down1_2 = (Down(64, 128))
        self.down2_2 = (Down(128, 256))
        self.down3_2 = (Down(256, 512))
        factor = 2 if bilinear else 1
        self.down4_2 = (Down(512, 1024 // factor))

        
        # 对应 x1 的融合 (64+64 -> 64)
        self.align1 = nn.Conv2d(64 * 2, 64, kernel_size=1)
        # 对应 x2 的融合 (128+128 -> 128)
        self.align2 = nn.Conv2d(128 * 2, 128, kernel_size=1)
        # 对应 x3 的融合 (256+256 -> 256)
        self.align3 = nn.Conv2d(256 * 2, 256, kernel_size=1)
        # 对应 x4 的融合 (512+512 -> 512)
        self.align4 = nn.Conv2d(512 * 2, 512, kernel_size=1)

        # 对应最底层的瓶颈层 (1024+1024 -> 1024)
        # 这里用 DoubleConv 来做更充分的融合，而不仅仅是降维
        self.bottleneck_fusion = DoubleConv((1024 // factor) * 2, 1024 // factor)


        # Decoder 
        # ----------------------------------------
        self.up1 = (Up(1024, 512 // factor, bilinear))
        self.up2 = (Up(512, 256 // factor, bilinear))
        self.up3 = (Up(256, 128 // factor, bilinear))
        self.up4 = (Up(128, 64, bilinear))
        self.outc = (OutConv(64, n_classes))

    def forward(self, x_he, x_ihc):
        # --- 1. 提取 HE 特征 ---
        x1_he = self.inc1(x_he)
        x2_he = self.down1_1(x1_he)
        x3_he = self.down2_1(x2_he)
        x4_he = self.down3_1(x3_he)
        x5_he = self.down4_1(x4_he)

        # --- 2. 提取 IHC 特征 ---
        x1_ihc = self.inc2(x_ihc)
        x2_ihc = self.down1_2(x1_ihc)
        x3_ihc = self.down2_2(x2_ihc)
        x4_ihc = self.down3_2(x3_ihc)
        x5_ihc = self.down4_2(x4_ihc)

        # --- 3. 融合 ---
        x5_cat = torch.cat([x5_he, x5_ihc], dim=1) 
        # 降维融合 -> (Batch, 1024, H, W)
        x5 = self.bottleneck_fusion(x5_cat)

        # --- 4. 跳跃连接融合 (Skip Connection Fusion) ---
        # 我们需要在进入 Up 模块之前，先把 Encoder 层的特征融合好
        
        # Layer 4 融合
        x4_cat = torch.cat([x4_he, x4_ihc], dim=1) # 512+512=1024
        x4 = self.align4(x4_cat)                   # 1024->512 (对齐)

        # Layer 3 融合
        x3_cat = torch.cat([x3_he, x3_ihc], dim=1)
        x3 = self.align3(x3_cat)

        # Layer 2 融合
        x2_cat = torch.cat([x2_he, x2_ihc], dim=1)
        x2 = self.align2(x2_cat)

        # Layer 1 融合
        x1_cat = torch.cat([x1_he, x1_ihc], dim=1)
        x1 = self.align1(x1_cat)

        # --- 5. 解码 (Decoder) ---

        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        logits = self.outc(x)
        return logits
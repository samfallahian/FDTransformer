"""Small-cube autoencoder: the v1 AttentionSE design scaled to 81 inputs.

v1 (encoder/autoencoderGEN3/models.py, Model_GEN3_05_AttentionSE) uses
375 -> 250 -> 150 -> 100 -> 47 with SE residual blocks, tanh latent and the same
MSE + 5e-5 * mean(z^2) loss. This keeps the topology, activations and loss and
scales widths by the same fractions of the input (2/3, 2/5, 4/15), giving
81 -> 54 -> 32 -> 22 -> latent. SE reduction is 4 (v1 uses 16 on wider layers).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from encoder_smaller_cube.cube_columns import INPUT_DIM, LATENT_DIM


class SEBlock(nn.Module):
    def __init__(self, dim, reduction=4):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(dim, max(1, dim // reduction)), nn.ReLU(inplace=True),
                                nn.Linear(max(1, dim // reduction), dim), nn.Sigmoid())

    def forward(self, x):
        return x * self.fc(x)


class SEResidualBlock(nn.Module):
    def __init__(self, dim, dropout_rate=0.2):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.se = SEBlock(dim)
        self.dropout = nn.Dropout(dropout_rate)
        self.act = nn.ELU()

    def forward(self, x):
        out = self.dropout(self.act(self.norm1(self.fc1(x))))
        out = self.se(self.norm2(self.fc2(out)))
        return self.act(out + x)


class SmallCubeAttentionSE(nn.Module):
    def __init__(self, input_dim=INPUT_DIM, latent_dim=LATENT_DIM, dropout_rate=0.2):
        super().__init__()
        h1, h2, h3 = round(input_dim * 2 / 3), round(input_dim * 2 / 5), round(input_dim * 4 / 15)
        self.input_dim, self.latent_dim = input_dim, latent_dim
        self.enc_in = nn.Linear(input_dim, h1)
        self.enc_res1 = SEResidualBlock(h1, dropout_rate)
        self.enc_down1 = nn.Linear(h1, h2)
        self.enc_res2 = SEResidualBlock(h2, dropout_rate)
        self.enc_down2 = nn.Linear(h2, h3)
        self.enc_res3 = SEResidualBlock(h3, dropout_rate)
        self.enc_out = nn.Linear(h3, latent_dim)
        self.dec_in = nn.Linear(latent_dim, h3)
        self.dec_res1 = SEResidualBlock(h3, dropout_rate)
        self.dec_up1 = nn.Linear(h3, h2)
        self.dec_res2 = SEResidualBlock(h2, dropout_rate)
        self.dec_up2 = nn.Linear(h2, h1)
        self.dec_res3 = SEResidualBlock(h1, dropout_rate)
        self.dec_out = nn.Linear(h1, input_dim)
        self.elu = nn.ELU()

    @torch.jit.export
    def encode(self, x):
        h = self.enc_res1(self.elu(self.enc_in(x)))
        h = self.enc_res2(self.elu(self.enc_down1(h)))
        h = self.enc_res3(self.elu(self.enc_down2(h)))
        return torch.tanh(self.enc_out(h))

    @torch.jit.export
    def decode(self, z):
        h = self.dec_res1(self.elu(self.dec_in(z)))
        h = self.dec_res2(self.elu(self.dec_up1(h)))
        h = self.dec_res3(self.elu(self.dec_up2(h)))
        return self.dec_out(h)

    def forward(self, x):
        z = self.encode(x.reshape(-1, self.input_dim))
        return self.decode(z), z

    def loss_function(self, recon, x, z):
        recon_loss = F.mse_loss(recon, x.reshape(-1, self.input_dim))
        l2 = torch.mean(z ** 2)
        return recon_loss + 5e-5 * l2, recon_loss, l2

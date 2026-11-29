import torch
import torch.nn as nn
import torch.nn.functional as F
from layers.Transformer_Encoder import Encoder, EncoderLayer
from layers.SWTAttention_Family import GeomAttentionLayer, GeomAttention
from layers.DWTAttention_Family import DWTGeomAttentionLayer
from layers.Embed import DataEmbedding_inverted


class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.output_attention = configs.output_attention
        self.use_norm = configs.use_norm
        self.geomattn_dropout = configs.geomattn_dropout
        experiment = getattr(configs, "experiment", "E0")
        self.alpha = {"E1": 0.0, "E3": 0.3}.get(experiment, configs.alpha)
        self.kernel_size = None if experiment == "E2" else configs.kernel_size
        rms_norm = experiment == "E4"

        enc_embedding = DataEmbedding_inverted(configs.seq_len, configs.d_model, configs.embed, configs.freq, configs.dropout)
        self.enc_embedding = enc_embedding

        def build_attention_layer():
            attention = GeomAttention(
                False,
                configs.factor,
                attention_dropout=configs.dropout,
                output_attention=configs.output_attention,
                alpha=self.alpha,
                dot_product_only=experiment == "E1",
            )

            if experiment == "E6":
                # E6: inicializa a DWT e a IDWT com a wavelet escolhida na CLI
                return DWTGeomAttentionLayer(
                    attention=attention,
                    d_channel=configs.dec_in,
                    d_model=configs.d_model,
                    m=configs.m,
                    geomattn_dropout=self.geomattn_dropout,
                    wv=configs.wv,
                )

            return GeomAttentionLayer(
                attention,
                configs.d_model,
                requires_grad=configs.requires_grad and experiment != "E2",
                wv=configs.wv,
                m=configs.m,
                d_channel=configs.dec_in,
                kernel_size=self.kernel_size,
                geomattn_dropout=self.geomattn_dropout,
                single_scale=experiment == "E3",
            )
        
        encoder = Encoder(
            [  
                EncoderLayer(
                    build_attention_layer(),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation,
                    rms_norm=rms_norm,
                    residual=experiment != "E5",
                ) for l in range(configs.e_layers) 
            ],
            # E4: troca também a normalização final do encoder, com o mesmo epsilon
            norm_layer=nn.RMSNorm(configs.d_model, eps=1e-5) if rms_norm else nn.LayerNorm(configs.d_model)
        )
        self.encoder = encoder

        projector = nn.Linear(configs.d_model, self.pred_len, bias=True)
        self.projector = projector


    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        if self.use_norm:
            means = x_enc.mean(1, keepdim=True).detach()
            x_enc = x_enc - means
            stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
            # x_enc /= stdev
            x_enc = x_enc / stdev

        _, _, N = x_enc.shape

        enc_embedding = self.enc_embedding
        encoder = self.encoder
        projector = self.projector
        # Linear Projection             B L N -> B L' (pseudo temporal tokens) N 
        enc_out = enc_embedding(x_enc, x_mark_enc) 

        # SimpleTM Layer                B L' N -> B L' N 
        enc_out, attns = encoder(enc_out, attn_mask=None)

        # Output Projection             B L' N -> B H (Horizon) N
        dec_out = projector(enc_out).permute(0, 2, 1)[:, :, :N] 

        if self.use_norm:
            dec_out = dec_out * (stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
            dec_out = dec_out + (means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))

        return dec_out, attns


    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        dec_out, attns = self.forecast(x_enc, None, None, None)
        return dec_out, attns
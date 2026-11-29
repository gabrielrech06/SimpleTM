import pywt
import torch
import torch.nn as nn
import torch.nn.functional as F


def _wavelet_filter(coefficients, channels):
    # E6: cada variável tem seus próprios coeficientes treináveis
    kernel = torch.tensor(coefficients, dtype=torch.float32).reshape(1, 1, -1)
    return nn.Parameter(kernel.repeat(channels, 1, 1))


class DWTDecomposition(nn.Module):
    def __init__(self, d_channel, d_model, m, wv="db1"):
        super().__init__()

        if m < 1:
            raise ValueError(f"m deve ser pelo menos 1, recebido {m}")
        if d_channel < 1:
            raise ValueError(f"d_channel deve ser positivo, recebido {d_channel}")
        if d_model < 1 or d_model % (2 ** m) != 0:
            raise ValueError(
                f"d_model deve ser positivo e divisível por 2**m, "
                f"recebidos d_model={d_model} e m={m}"
            )

        self.d_channel = d_channel
        self.d_model = d_model
        self.m = m

        wavelet = pywt.Wavelet(wv)
        self.padding = wavelet.dec_len // 2 - 1
        # E6: inverte os filtros de análise porque o conv1d no PyTorch faz correlação cruzada
        self.h0 = _wavelet_filter(wavelet.dec_lo[::-1], d_channel)
        self.h1 = _wavelet_filter(wavelet.dec_hi[::-1], d_channel)

    def forward(self, x):
        if x.ndim != 3 or x.shape[1:] != (self.d_channel, self.d_model):
            raise ValueError(
                f"Esperado [B, {self.d_channel}, {self.d_model}], "
                f"recebido {tuple(x.shape)}"
            )

        approx = x
        coeffs = []

        for _ in range(self.m):
            extended = approx
            if self.padding:
                # E6: padding circular para manter as dimensões esperadas mesmo usando db4
                length = approx.size(-1)
                indices = torch.arange(-self.padding, length + self.padding, device=approx.device)
                extended = approx.index_select(-1, indices.remainder(length))
            detail = F.conv1d(extended, self.h1, stride=2, groups=self.d_channel)
            approx = F.conv1d(extended, self.h0, stride=2, groups=self.d_channel)
            coeffs.append(detail)

        coeffs.append(approx)
        return coeffs

class DWTReconstruction(nn.Module):
    def __init__(self, d_channel, m, wv="db1"):
        super().__init__()

        if m < 1:
            raise ValueError(f"m deve ser pelo menos 1, recebido {m}")
        if d_channel < 1:
            raise ValueError(f"d_channel deve ser positivo, recebido {d_channel}")

        self.d_channel = d_channel
        self.m = m

        wavelet = pywt.Wavelet(wv)
        self.padding = wavelet.rec_len // 2 - 1
        # E6: conv_transpose1d usa os filtros de síntese na ordem do PyWavelets
        self.g0 = _wavelet_filter(wavelet.rec_lo, d_channel)
        self.g1 = _wavelet_filter(wavelet.rec_hi, d_channel)

    def forward(self, coeffs):
        if len(coeffs) != self.m + 1:
            raise ValueError(
                f"Esperadas {self.m + 1} bandas, recebidas {len(coeffs)}"
            )

        approx = coeffs[-1]
        if approx.ndim != 3 or approx.shape[1] != self.d_channel:
            raise ValueError(
                f"Esperada aproximação [B, {self.d_channel}, L], "
                f"recebido {tuple(approx.shape)}"
            )

        for level in range(self.m, 0, -1):
            detail = coeffs[level - 1]
            if detail.shape != approx.shape:
                raise ValueError(
                    f"No nível {level}, detalhe {tuple(detail.shape)} "
                    f"e aproximação {tuple(approx.shape)} devem ter a mesma forma"
                )

            low_part = F.conv_transpose1d(
                approx, self.g0, stride=2, groups=self.d_channel
            )
            high_part = F.conv_transpose1d(
                detail, self.g1, stride=2, groups=self.d_channel
            )
            reconstructed = low_part + high_part
            if self.padding:
                # E6: soma as contribuições das bordas na posição periódica de destino
                length = 2 * approx.size(-1)
                indices = torch.arange(reconstructed.size(-1), device=reconstructed.device) - self.padding
                periodic = reconstructed.new_zeros((*reconstructed.shape[:-1], length))
                reconstructed = periodic.index_add(-1, indices.remainder(length), reconstructed)
            approx = reconstructed

        return approx

class DWTOutputProjection(nn.Module):
    def __init__(self, band_lengths):
        super().__init__()
        self.projections = nn.ModuleList([
            nn.Linear(length, length) for length in band_lengths
        ])

    def forward(self, bands):
        if len(bands) != len(self.projections):
            raise ValueError(
                f"Esperadas {len(self.projections)} bandas, recebidas {len(bands)}"
            )

        return [
            projection(band)
            for projection, band in zip(self.projections, bands)
        ]

class DWTQKVProjection(nn.Module):
    def __init__(self, d_model, m, geomattn_dropout):
        super().__init__()

        if m < 1 or d_model < 1 or d_model % (2 ** m) != 0:
            raise ValueError(
                f"Esperado m >= 1 e d_model positivo e divisível por 2**m, "
                f"recebidos d_model={d_model} e m={m}"
            )

        detail_lengths = [d_model // (2 ** level) for level in range(1, m + 1)]
        self.band_lengths = detail_lengths + [detail_lengths[-1]]

        def make_projections():
            return nn.ModuleList([
                nn.Sequential(
                    nn.Linear(length, length),
                    nn.Dropout(geomattn_dropout),
                )
                for length in self.band_lengths
            ])

        self.query_projections = make_projections()
        self.key_projections = make_projections()
        self.value_projections = make_projections()

    def forward(self, coeffs):
        if len(coeffs) != len(self.band_lengths):
            raise ValueError(
                f"Esperadas {len(self.band_lengths)} bandas, recebidas {len(coeffs)}"
            )

        queries = []
        keys = []
        values = []

        for index, band in enumerate(coeffs):
            length = self.band_lengths[index]
            if band.ndim != 3 or band.shape[-1] != length:
                raise ValueError(
                    f"Banda {index}: esperado [B, C, {length}], "
                    f"recebido {tuple(band.shape)}"
                )

            queries.append(self.query_projections[index](band))
            keys.append(self.key_projections[index](band))
            values.append(self.value_projections[index](band))

        return queries, keys, values

    
def apply_dwt_attention(attention, queries, keys, values):
    if not queries or len(queries) != len(keys) or len(queries) != len(values):
        raise ValueError("Q, K e V devem ter o mesmo número de bandas, maior que zero")

    outputs = []
    score_means = []

    for q, k, v in zip(queries, keys, values):
        q = q.transpose(1, 2).unsqueeze(2)
        k = k.transpose(1, 2).unsqueeze(2)
        v = v.transpose(1, 2).unsqueeze(2)

        output, score_mean = attention(q, k, v)

        outputs.append(output.squeeze(2).transpose(1, 2))
        score_means.append(score_mean)

    return outputs, score_means

class DWTGeomAttentionLayer(nn.Module):
    def __init__(self, attention, d_channel, d_model, m, geomattn_dropout, wv="db1"):
        super().__init__()
        self.inner_attention = attention
        self.dwt = DWTDecomposition(d_channel, d_model, m, wv=wv)
        self.qkv = DWTQKVProjection(d_model, m, geomattn_dropout)
        self.out_projection = DWTOutputProjection(self.qkv.band_lengths)
        self.idwt = DWTReconstruction(d_channel, m, wv=wv)

    def forward(self, queries, keys, values, attn_mask=None, tau=None, delta=None):
        # E6: decompõe uma vez e usa as mesmas bandas como entrada de Q, K e V
        coeffs = self.dwt(queries)
        q, k, v = self.qkv(coeffs)

        attended, score_means = apply_dwt_attention(self.inner_attention, q, k, v)
        projected = self.out_projection(attended)
        reconstructed = self.idwt(projected)

        score_counts = [length ** 2 for length in self.qkv.band_lengths]
        mean_abs_score = sum(
            mean * count for mean, count in zip(score_means, score_counts)
        ) / sum(score_counts)

        return reconstructed, mean_abs_score
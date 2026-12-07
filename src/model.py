"""
GPT 모델 구성 요소.  (교재 4장)

[학생 구현] LayerNorm.forward, FeedForward.__init__, TransformerBlock.forward,
            GPTModel.forward, generate_text_simple
[제공]     GELU, LayerNorm·TransformerBlock·GPTModel의 __init__

속성 이름은 교재와 같습니다.
  LayerNorm: scale, shift / TransformerBlock: att, ff, norm1, norm2, drop_shortcut
  GPTModel: tok_emb, pos_emb, drop_emb, trf_blocks, final_norm, out_head
finetune.py와 테스트가 이 이름으로 접근하니 바꾸지 마세요.
"""
import torch
import torch.nn as nn

try:
    from .attention import MultiHeadAttention
except ImportError:
    from attention import MultiHeadAttention


class LayerNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x):
        """
        TODO (3줄): 마지막 차원(feature)의 평균과 분산으로 정규화한 뒤 scale/shift를 적용합니다.

            out = scale * (x - mean) / sqrt(var + eps) + shift

        주의:
        - batch 차원이 아니라 **마지막 차원**을 정규화합니다. dim=-1, keepdim=True
        - 분산은 unbiased=False (편향 분산)를 씁니다. nn.LayerNorm과 수치를 맞추기 위함입니다.
        - `return x`로 두면 shape 테스트는 통과하지만 평균/표준편차 테스트에서 잡힙니다.
        """
        #층을 여러 번 통과하면 어떤 값은 엄청 커지고 어떤 값은 0에 가까워져 학습(기울기 계산)이 불안정해집니다.
        #각 토큰의 특징 차원(dim=-1)마다 평균 0, 분산 1로 맞춰서 숫자 크기를 일정하게 정돈해 주는 것입니다.
        mean = x.mean(dim=-1, keepdim = True)

        #통계의 표본분산(N-1로 나눔)이 아니라 N으로 나누는 모분산을 쓰는 PyTorch 기본 nn.LayerNorm과 결과를 똑같이 맞추기 위해서 unbiased를 씀
        var = x.var(dim=-1, keepdim=True, unbiased=False)

        #eps : 혹시 입력 숫자가 다 똑같아서 분산(var)이 0이 될 때, 0으로 나누어 NaN이 뜨는 것을 막는 안전장치입니다.
        #무조건 평균 0, 분산 1로 고정해 버리면 모델의 표현력이 제한될 수 있습니다.
        #학습하면서 모델이 "이 층에서는 값을 살짝 키우거나(scale) 옆으로 미는(shift) 게 더 잘 맞히네" 하고 스스로 조절할 수 있게 학습 가능한 손잡이(nn.Parameter)를 달아두는 것입니다. (처음엔 scale=1, shift=0으로 시작)
        return self.scale * (x - mean) / (var + self.eps) ** 0.5 + self.shift


class GELU(nn.Module):
    """[제공] 교재 4.3의 tanh 근사 GELU. ReLU와 달리 음수 입력에도 작은 기울기가 남습니다."""

    def forward(self, x):
        return 0.5 * x * (1 + torch.tanh(
            torch.sqrt(torch.tensor(2.0 / torch.pi)) * (x + 0.044715 * torch.pow(x, 3))))


class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(cfg["emb_dim"], cfg["ffn_dim"]),
            GELU(),
            nn.Linear(4 * cfg["emb_dim"], cfg["emb_dim"]),
        )

    def forward(self, x):
        return self.layers(x)


class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.att = MultiHeadAttention(
            d_in=cfg["emb_dim"], d_out=cfg["emb_dim"],
            context_length=cfg["context_length"], num_heads=cfg["n_heads"],
            dropout=cfg["drop_rate"], qkv_bias=cfg["qkv_bias"])
        self.ff = FeedForward(cfg)
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.norm2 = LayerNorm(cfg["emb_dim"])
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])

    def forward(self, x):
        shortcut = x
        x = self.norm1(x)
        x = self.att(x)
        x = self.drop_shortcut(x)
        x = x + shortcut

        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)
        x = x + shortcut

        return x


class GPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        #nn.Embedding(x,y)은 "세로 x줄 × 가로 y칸짜리 표를 만들어라"는 표의 크기 선언입니다.
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])
        self.trf_blocks = nn.Sequential(
            *[TransformerBlock(cfg) for _ in range(cfg["n_layers"])])
        self.final_norm = LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

    def forward(self, in_idx):
        """
        TODO (약 7줄): token ID에서 logits까지 계산합니다.

            in_idx (B, T)
            -> token embedding (B, T, C) + position embedding (T, C)   브로드캐스팅으로 더함
            -> drop_emb -> trf_blocks -> final_norm
            -> out_head -> logits (B, T, vocab_size)

        - 위치 인덱스는 0..T-1입니다. 입력과 같은 device에 만들어야 GPU에서 오류가 나지 않습니다.
        - logits는 softmax 전 점수입니다. loss는 train.py의 calc_loss_batch에서 계산합니다.
        """
        #in_idx는 아직 임베딩 전인 정수 토큰 ID 묶음이라서 (B, T) 2차원입니다.
        #shape에는 숫자 2개만 들어있고, batch_size에는 B(2), seq_len에는 T(3)가 각각 들어갑니다.
        batch_size, seq_len = in_idx.shape 
        tok_emb = self.tok_emb(in_idx) 
        
        #torch.arange(seq_len): 0부터 seq_len - 1까지 숫자를 순서대로 나열한 [0, 1, 2, ...] 1차원 텐서((T,))를 만듭니다. 통과하면 (T, C)가 됩니다.
        #in_idx.device 에는 현재 올라가 있는 장치 이름("cpu" 또는 GPU인 "cuda:0")이 들어있습니다. 
        #입력이 GPU에 있는데 위치 번호만 CPU에 만들어지면 에러가 나므로 같은 장치에 만들라고 지정하는 것입니다.
        pos_embeds = self.pos_emb(torch.arange(seq_len,device=in_idx.device)) 

        #tok_emb은 (B, T, C) 3차원이고, pos_embeds는 (T, C) 2차원입니다.
        #PyTorch의 브로드캐스팅 덕분에, 뒤쪽 (T, C) 크기가 같으면 B개 문장 전체에 똑같은 (T, C) 위치 벡터가 자동으로 복사되어 칸별로 더해집니다! (결과: (B, T, C))
        x = tok_emb + pos_embeds

        #드롭 아웃 설정
        x = self.drop_emb(x) 

        #TransformerBlock(Attention + FFN)을 n_layers층만큼 차례대로 줄줄이 통과시키는 과정입니다. 
        # Shape은 (B, T, C)로 유지되면서 문맥이 깊어집니다.
        x = self.trf_blocks(x) 

        #블록을 여러 층 통과하며 숫자 크기가 들쭉날쭉해졌을 수 있으므로, 마지막 예측 직전에 LayerNorm으로 평균 0, 분산 1 근처로 깔끔하게 정돈하는 과정입니다.
        x = self.final_norm(x) 

        #emb_dim(C) 길이의 최종 문맥 벡터를 vocab_size개 전체 단어 후보에 대한 점수(logits)로 바꾸는 마지막 선형 층입니다.
        #Shape: (B, T, C) → (B, T, vocab_size)
        logits = self.out_head(x) 

        return logits

        

def generate_text_simple(model, idx, max_new_tokens, context_size):
    """
    TODO (약 7줄): greedy 방식으로 max_new_tokens개를 이어 붙입니다.  (교재 4.7)

    max_new_tokens번 반복하면서:
      1) idx의 뒤쪽 context_size개만 잘라 model에 넣는다   (context window 초과 방지)
      2) 마지막 위치의 logits만 꺼낸다
      3) 가장 점수가 높은 token 하나를 고른다              (B, 1) 모양 유지
      4) idx 뒤에 이어 붙인다

    Args:    idx (B, T)
    Returns: (B, T + max_new_tokens)

    생성 중에는 gradient가 필요 없으므로 torch.no_grad()로 감쌉니다.
    temperature/top-k를 붙인 확장판은 train.py의 generate()로 제공됩니다.
    """
    raise NotImplementedError("generate_text_simple을 구현하세요.")

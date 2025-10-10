import torch
import torch.nn as nn
from transformers import BeitConfig, BeitModel
from transformers import BeitConfig, BeitForMaskedImageModeling

from transformers import BeitConfig, BeitForMaskedImageModeling
import torch
import torch.nn as nn

def get_truncated_backbone(ckpt_path: str, num_layers: int):
    """
    Load a randomly initialized BEiT backbone (not ImageNet-pretrained)
    and keep only the first `num_layers` transformer blocks.
    Then load your self-supervised Galaxy checkpoint weights.
    """
    print(f"[INFO] Loading random BEiT backbone and truncating to {num_layers} layers.")
    config = BeitConfig(
        image_size=224,
        patch_size=16,
        vocab_size=8192,
        use_mask_token=True,
        add_pooling_layer=False,
    )

    # Random init
    full_model = BeitForMaskedImageModeling(config)

    state_dict = torch.load(ckpt_path, map_location="cpu")["state_dict"]
    full_model.load_state_dict(state_dict, strict=False)

    encoder_layers = full_model.beit.encoder.layer
    full_model.beit.encoder.layer = nn.ModuleList(encoder_layers[:num_layers])

    return full_model.beit


def get_backbone(ckpt_path="beit_pretrained.ckpt") -> BeitModel:
    config = BeitConfig()
    model = BeitModel(config)
    state = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(state["state_dict"], strict=False)
    for p in model.parameters():
        p.requires_grad = False
    return model

def get_unfrozen_backbone(ckpt_path: str):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    sd = ckpt.get("state_dict", ckpt)

    unwrapped = {}
    for k, v in sd.items():
        if k.startswith("model."):
            unwrapped[k[len("model."):]] = v  
        else:
            unwrapped[k] = v

    config = BeitConfig(
        image_size=224,
        patch_size=16,
        vocab_size=8192,
        use_mask_token=True,      
        add_pooling_layer=False,  
    )
    full = BeitForMaskedImageModeling(config)

    missing, unexpected = full.load_state_dict(unwrapped, strict=False)
    print("[load] missing:", missing[:8], "...", len(missing))
    print("[load] unexpected:", unexpected[:8], "...", len(unexpected))

    backbone = full.beit

    for p in backbone.parameters():
        p.requires_grad = True
    backbone.train()
    return backbone

class CosineLinear(nn.Module):
    def __init__(self, in_dim, num_classes, tau=10.0):
        super().__init__()
        self.W = nn.Parameter(torch.randn(num_classes, in_dim))
        nn.init.kaiming_normal_(self.W, nonlinearity="linear")
        self.tau = tau

    def forward(self, x):
        x = nn.functional.normalize(x, dim=-1)
        W = nn.functional.normalize(self.W, dim=-1)
        logits = self.tau * (x @ W.t())
        return logits

class LinearProbe(nn.Module):
    def __init__(self, backbone: BeitModel, hidden_size: int, num_classes: int):
        super().__init__()
        self.backbone = backbone
        self.bn = nn.BatchNorm1d(hidden_size, affine=False)
        self.classifier = CosineLinear(hidden_size, num_classes, tau=10.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.backbone(x)
        cls_emb = out.last_hidden_state.mean(dim=1)
        cls_emb = self.bn(cls_emb)
        return self.classifier(cls_emb)


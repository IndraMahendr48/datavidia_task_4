"""Model builders for Task-4: ADE20K-panoptic pretrained Mask2Former (Swin-L) and EoMT (DINOv2 ViT-L),
both public pure-vision checkpoints on Hugging Face (no text encoder, no prompts).

Instead of discarding the pretrained 150-class ADE20K classifier, the task head keeps it and groups
its classes into the 4 task classes (+ "no object"). A group's logit is the logsumexp of its members'
logits, so the softmax over groups equals the summed probability of the ADE classes in each group.
The grouping (ADE class -> Alfa/Beta/Gama/Delta/void) is learned from the 302 training images
(see runs/zs/zs_eval.py) and stored in the checkpoint.
"""
import json
import os

import torch
import torch.nn as nn

# transformers would otherwise fetch optional activation kernels from the Hub at run time
os.environ.setdefault("USE_HUB_KERNELS", "NO")

# Pinned Hugging Face commits of the public pretrained weights
MODEL_REVISIONS = {
    "facebook/mask2former-swin-large-ade-panoptic": "ae53ed7ab37f8ea74f23d0e4f8c3d83c184a0caa",
    "facebook/mask2former-swin-large-coco-panoptic": "85b535928a783691eaf27467a573b26d543336ea",
}

TASK_CLASSES = 4  # 0 Alfa, 1 Beta, 2 Gama, 3 Delta ; index 4 = no object


def family_of(model_name: str) -> str:
    return "eomt" if "eomt" in model_name.lower() else "m2f"


class GroupedClassHead(nn.Module):
    """Pretrained K-way classifier followed by a fixed many-to-one grouping into G task classes."""

    def __init__(self, linear: nn.Linear, groups):
        super().__init__()
        self.linear = linear
        mask = torch.full((len(groups), linear.out_features), float("-inf"))
        for g, members in enumerate(groups):
            mask[g, list(members)] = 0.0
        self.group_mask = nn.Buffer(mask)

    def forward(self, x):
        z = self.linear(x)
        return torch.logsumexp(z.unsqueeze(-2) + self.group_mask.to(z.dtype), dim=-1)


def groups_from_mapping(id2label: dict, mapping: dict):
    """mapping: {ade label name: 0 void | 1 Alfa | 2 Beta | 3 Gama | 4 Delta} -> 5 index groups."""
    norm = {k.strip().lower(): int(v) for k, v in mapping.items()}
    k_total = len(id2label) + 1  # + no-object logit (last)
    groups = [[] for _ in range(TASK_CLASSES + 1)]
    for idx, name in id2label.items():
        c = norm.get(str(name).strip().lower(), 0)
        groups[c - 1 if c > 0 else TASK_CLASSES].append(int(idx))
    groups[TASK_CLASSES].append(k_total - 1)
    for g in range(TASK_CLASSES):
        assert groups[g], f"task class {g + 1} has no ADE member"
    return groups


def _expand_m2f_queries(model, num_queries: int):
    old_q = model.config.num_queries
    if num_queries <= old_q:
        return
    dec = model.model.transformer_module
    for attr in ("queries_features", "queries_embedder"):
        emb = getattr(dec, attr)
        new_emb = nn.Embedding(num_queries, emb.weight.shape[1])
        with torch.no_grad():
            new_emb.weight[:old_q].copy_(emb.weight)
            reps = -(-(num_queries - old_q) // old_q)
            extra = emb.weight.repeat(reps, 1)[: num_queries - old_q]
            new_emb.weight[old_q:].copy_(extra + 0.01 * torch.randn_like(extra))
        setattr(dec, attr, new_emb)
    model.config.num_queries = num_queries
    if hasattr(dec, "num_queries"):
        dec.num_queries = num_queries
    print(f"Expanded Mask2Former queries: {old_q} -> {num_queries}", flush=True)


def build_model(model_name: str, mapping=None, num_queries: int = 200, pretrained: bool = True):
    """Build a task model. `mapping` (dict or path) enables the grouped ADE head; without it the
    classifier is re-initialised for 4 classes (old behaviour)."""
    fam = family_of(model_name)
    if fam == "eomt":
        from transformers import EomtForUniversalSegmentation as Cls
        from transformers.models.eomt.modeling_eomt import EomtLoss as Loss
    else:
        from transformers import Mask2FormerForUniversalSegmentation as Cls
        from transformers.models.mask2former.modeling_mask2former import Mask2FormerLoss as Loss
    kw = {"revision": MODEL_REVISIONS[model_name]} if model_name in MODEL_REVISIONS else {}

    if isinstance(mapping, str):
        mapping = json.load(open(mapping))

    if mapping is None:
        model = Cls.from_pretrained(model_name, num_labels=TASK_CLASSES, ignore_mismatched_sizes=True, **kw)
    else:
        if pretrained:
            model = Cls.from_pretrained(model_name, **kw)
        else:  # architecture only (weights come from a task checkpoint)
            from transformers import AutoConfig
            model = Cls(AutoConfig.from_pretrained(model_name, **kw))
        id2label = {int(k): v for k, v in model.config.id2label.items()}
        groups = groups_from_mapping(id2label, mapping)
        model.class_predictor = GroupedClassHead(model.class_predictor, groups)
        model.config.num_labels = TASK_CLASSES
        model.config.id2label = {0: "Alfa", 1: "Beta", 2: "Gama", 3: "Delta"}
        model.config.label2id = {v: k for k, v in model.config.id2label.items()}
        model.criterion = Loss(config=model.config, weight_dict=model.weight_dict)
        sizes = [len(g) for g in groups]
        print(f"Grouped ADE head: members per class (Alfa,Beta,Gama,Delta,void+noobj) = {sizes}", flush=True)

    if fam == "m2f":
        _expand_m2f_queries(model, num_queries)
    return model


def is_eomt(model) -> bool:
    return getattr(model.config, "model_type", "") == "eomt"


def input_size_fixed(model):
    """EoMT needs a square input of exactly config.image_size (fixed position embeddings)."""
    return int(model.config.image_size) if is_eomt(model) else None


def forward(model, pixel_values, pixel_mask=None, mask_labels=None, class_labels=None):
    if is_eomt(model):
        return model(pixel_values=pixel_values, mask_labels=mask_labels, class_labels=class_labels)
    return model(pixel_values=pixel_values, pixel_mask=pixel_mask, mask_labels=mask_labels, class_labels=class_labels)


def backbone_param_names(model):
    """Names of parameters that belong to the pretrained image encoder (get the low LR / freezing)."""
    names = []
    for n, _ in model.named_parameters():
        if is_eomt(model):
            if n.startswith("embeddings.") or (n.startswith("layers.") and int(n.split(".")[1]) < model.config.num_hidden_layers - model.config.num_blocks):
                names.append(n)
        elif "pixel_level_module.encoder" in n:
            names.append(n)
    return set(names)


def freeze_backbone(model, keep_last: int = 0, frozen_dtype=None):
    """Freeze the image encoder, optionally keeping its last `keep_last` blocks/stages trainable.
    `frozen_dtype` (e.g. torch.bfloat16) stores frozen weights in half precision to save VRAM; use it
    only with autocast, which casts mixed inputs per op."""
    bb = backbone_param_names(model)
    n_frozen = 0
    for n, p in model.named_parameters():
        if n not in bb:
            continue
        trainable = False
        if keep_last > 0:
            if is_eomt(model) and n.startswith("layers."):
                first_query_block = model.config.num_hidden_layers - model.config.num_blocks
                trainable = int(n.split(".")[1]) >= first_query_block - keep_last
            elif not is_eomt(model) and ".encoder.layers." in n:
                stage = int(n.split(".encoder.layers.")[1].split(".")[0])
                trainable = stage >= 4 - keep_last
        p.requires_grad_(trainable)
        if not trainable and frozen_dtype is not None:
            p.data = p.data.to(frozen_dtype)
        n_frozen += int(not trainable)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Frozen {n_frozen} encoder tensors; trainable params = {n_train / 1e6:.1f}M", flush=True)

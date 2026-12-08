# SPDX-License-Identifier: Apache-2.0
# See NOTICE for upstream attribution.
"""Backbone adapters for training and block-32 decoding."""
from __future__ import annotations

import gc
import inspect
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypedDict

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.utils as _tf_utils
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from foldblock.data import format_user_prompt
from foldblock.masks import (
    bool_mask_to_additive,
    build_single_stream_reverse_mask,
    build_two_stream_forward_mask,
    per_view_ce_loss,
)
from foldblock.views import BLOCK_SIZE


@dataclass(frozen=True)
class BackboneSpec:
    key: str
    default_hf_id: str
    mask_id: int
    shift: int  # 1 for Fast-dLLM v2 (h[p-1] predicts x[p]); 0 for SDAR / LLaDA (h[p] predicts x[p])
    pad_to_block: bool


BACKBONES: dict[str, BackboneSpec] = {
    "fast": BackboneSpec(
        key="fast",
        default_hf_id="Efficient-Large-Model/Fast_dLLM_v2_7B",
        mask_id=151665,
        shift=1,
        pad_to_block=False,
    ),
    "sdar": BackboneSpec(
        key="sdar",
        default_hf_id="JetLM/SDAR-8B-Chat",
        mask_id=151669,
        shift=0,
        pad_to_block=True,
    ),
    "llada": BackboneSpec(
        key="llada",
        default_hf_id="inclusionAI/LLaDA2.0-mini",
        mask_id=156895,
        shift=0,
        pad_to_block=False,
    ),
}

DENSE_LORA_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]

LLADA_NON_EXPERT_MODULES = ("query_key_value", "dense", "gate_proj", "up_proj", "down_proj")


def _ensure_llada_transformers_compat() -> None:
    """Expose the TransformersKwargs type expected by LLaDA."""
    if not hasattr(_tf_utils, "TransformersKwargs"):
        class TransformersKwargs(TypedDict, total=False):
            pass
        _tf_utils.TransformersKwargs = TransformersKwargs


def _unwrap_core(model: Any) -> Any:
    """Return the underlying CausalLM holding `.model` and `.lm_head`.

    PeftModel defines `.model` (LoraModel) while forwarding `.lm_head` via __getattr__,
    so call `get_base_model()` before checking attributes.
    """
    cur = model
    if isinstance(cur, PeftModel) or hasattr(cur, "get_base_model"):
        cur = cur.get_base_model()
    for _ in range(4):
        if hasattr(cur, "model") and hasattr(cur, "lm_head"):
            return cur
        if hasattr(cur, "base_model"):
            cur = cur.base_model
        else:
            break
    return cur


class BlockDiffusionWrapper:
    """Training and block-32 decoding wrapper for Fast-dLLM v2, SDAR-8B, and LLaDA2.0-mini."""

    def __init__(
        self,
        model_type: str,
        model_name_or_path: str | None = None,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        local_files_only: bool = False,
    ) -> None:
        if model_type not in BACKBONES:
            raise ValueError(f"Unsupported model_type={model_type!r}; choose from {sorted(BACKBONES)}")
        self.spec = BACKBONES[model_type]
        self.model_type = model_type
        self.device = torch.device(device)
        self.dtype = dtype
        self.model_id = model_name_or_path or self.spec.default_hf_id

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_id,
            trust_remote_code=True,
            local_files_only=local_files_only,
        )
        load_kwargs: dict[str, Any] = {
            "trust_remote_code": True,
            "local_files_only": local_files_only,
            "torch_dtype": dtype,
            "device_map": {"": str(self.device)},
        }
        if model_type == "llada":
            _ensure_llada_transformers_compat()
            load_kwargs["attn_implementation"] = "sdpa"
        self.model = AutoModelForCausalLM.from_pretrained(self.model_id, **load_kwargs)
        if model_type in ("fast", "sdar"):
            self.model.eval()

        # Pass the training mask through Fast-dLLM v2's eval attention path.
        self._active_fast_mask: torch.Tensor | None = None
        core = _unwrap_core(self.model)
        if model_type == "fast":
            if not hasattr(core.model, "eval_mask"):
                raise RuntimeError(
                    f"Fast-dLLM v2 checkpoint {self.model_id!r} is missing `model.eval_mask`; "
                    "cannot enforce explicit 1L/2L boolean attention masks."
                )
            orig_eval_mask = core.model.eval_mask

            def _patched_eval_mask(*args: Any, **kwargs: Any) -> Any:
                if self._active_fast_mask is not None:
                    return self._active_fast_mask
                return orig_eval_mask(*args, **kwargs)

            core.model.eval_mask = _patched_eval_mask

        self._sdar_supports_store_kv = (
            model_type == "sdar"
            and "store_kv" in inspect.signature(core.model.forward).parameters
        )

        self.mask_id = self.spec.mask_id
        if self.tokenizer.pad_token_id is not None and self.tokenizer.pad_token_id != self.mask_id:
            self.pad_id = int(self.tokenizer.pad_token_id)
        elif self.tokenizer.eos_token_id is not None:
            eos_val = self.tokenizer.eos_token_id
            self.pad_id = int(eos_val[0] if isinstance(eos_val, list) else eos_val)
        else:
            raise ValueError(f"Tokenizer for {self.model_id!r} defines neither pad_token_id nor eos_token_id.")
        self.banned_ids: set[int] = set(self.tokenizer.all_special_ids) | {self.mask_id, self.pad_id}

    def attach_lora(
        self,
        r: int = 32,
        lora_alpha: int = 64,
        lora_dropout: float = 0.05,
        target_modules: list[str] | None = None,
        seed: int = 3407,
    ) -> None:
        torch.manual_seed(seed)
        if target_modules is None:
            if self.model_type == "llada":
                # Exclude MoE experts from LoRA.
                matched = [
                    name
                    for name, mod in self.model.named_modules()
                    if isinstance(mod, nn.Linear)
                    and ".experts." not in name
                    and name.split(".")[-1] in LLADA_NON_EXPERT_MODULES
                ]
                if not matched:
                    raise RuntimeError(
                        f"Could not find non-expert linear modules {LLADA_NON_EXPERT_MODULES} in {self.model_id!r}; "
                        "pass `target_modules` explicitly."
                    )
                target_modules_arg: list[str] | str = "(?:" + "|".join(re.escape(n) for n in matched) + ")"
            else:
                target_modules_arg = list(DENSE_LORA_MODULES)
        else:
            target_modules_arg = target_modules
        cfg = LoraConfig(
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=target_modules_arg,
            bias="none",
        )
        self.model = get_peft_model(self.model, cfg)
        self.set_train_mode()

    def set_train_mode(self) -> None:
        """Select the exact attention forward path used during training.

        Fast-dLLM v2 and SDAR-8B accept explicit 4D boolean attention masks through their
        eval-mode attention branch (without disabling autograd), so we keep the backbone in
        `.eval()` while enabling `lora_dropout`. LLaDA2.0-mini uses standard `.train()`.
        """
        if self.model_type == "llada":
            self.model.train()
            return
        self.model.eval()
        for name, module in self.model.named_modules():
            if "lora_dropout" in name and isinstance(module, nn.Dropout):
                module.train()

    def load_lora(self, adapter_dir: str | Path, merge: bool = False) -> None:
        """Load an adapter, optionally merging it into the base weights."""
        self.model = PeftModel.from_pretrained(self.model, str(adapter_dir))
        if merge:
            self.model = self.model.merge_and_unload()

    def save_lora(self, out_dir: str | Path, merge_full: bool = False) -> None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        if merge_full and hasattr(self.model, "merge_and_unload"):
            merged = self.model.merge_and_unload()
            merged.save_pretrained(out)
            self.tokenizer.save_pretrained(out)
        else:
            self.model.save_pretrained(out)
            self.tokenizer.save_pretrained(out)

    def _run_backbone(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        bool_mask: torch.Tensor,
    ) -> torch.Tensor:
        core = _unwrap_core(self.model)
        if self.model_type == "fast":
            self._active_fast_mask = bool_mask
            try:
                out = core.model(
                    input_ids=input_ids,
                    attention_mask=bool_mask,
                    position_ids=position_ids,
                    use_cache=False,
                )
                return out.last_hidden_state
            finally:
                self._active_fast_mask = None
        if self.model_type == "llada":
            att = bool_mask_to_additive(bool_mask, dtype=self.dtype)
            out = core.model(
                input_ids=input_ids,
                attention_mask=att,
                position_ids=position_ids,
                use_cache=False,
            )
            return out.last_hidden_state
        # SDAR accepts 4D boolean attention mask in eval-mode attention path
        sdar_kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": bool_mask,
            "position_ids": position_ids,
            "use_cache": False,
        }
        if self._sdar_supports_store_kv:
            sdar_kwargs["store_kv"] = False
        out = core.model(**sdar_kwargs)
        return out.last_hidden_state

    def compute_forward_loss(self, views: list[dict[str, Any]]) -> torch.Tensor:
        """Compute native 2L two-stream block-causal loss L_fwd (Eq. 1)."""
        if not views:
            return torch.tensor(0.0, device=self.device, requires_grad=True)
        bsz = len(views)
        max_len = max(len(v["ids"]) for v in views)
        noisy = torch.full((bsz, max_len), self.pad_id, dtype=torch.long, device=self.device)
        clean = torch.full((bsz, max_len), self.pad_id, dtype=torch.long, device=self.device)
        valid_lens: list[int] = []
        owners: list[int] = []
        positions: list[int] = []
        gold: list[int] = []

        for i, v in enumerate(views):
            n = len(v["ids"])
            noisy[i, :n] = torch.tensor(v["ids"], dtype=torch.long, device=self.device)
            clean[i, :n] = torch.tensor(v["clean_ids"], dtype=torch.long, device=self.device)
            valid_lens.append(int(v["valid_len"]))
            for pos, g in zip(v["targets"], v["gold"]):
                if pos >= self.spec.shift:
                    owners.append(i)
                    positions.append(pos - self.spec.shift)
                    gold.append(g)

        x = torch.cat([noisy, clean], dim=1)
        idx = torch.arange(max_len, device=self.device)
        pos_ids = torch.cat([idx, idx], dim=0)[None, :].expand(bsz, -1)
        mask = build_two_stream_forward_mask(valid_lens, max_len, BLOCK_SIZE, device=self.device)

        h = self._run_backbone(x, pos_ids, mask)
        core = _unwrap_core(self.model)
        o_t = torch.tensor(owners, dtype=torch.long, device=self.device)
        p_t = torch.tensor(positions, dtype=torch.long, device=self.device)
        g_t = torch.tensor(gold, dtype=torch.long, device=self.device)
        logits = core.lm_head(h[o_t, p_t]).float()
        return per_view_ce_loss(logits, g_t, o_t, num_views=bsz)

    def compute_reverse_loss(self, views: list[dict[str, Any]]) -> torch.Tensor:
        """Compute FoldBlock 1L single-stream folded reverse loss L_rev (Eq. 2)."""
        if not views:
            return torch.tensor(0.0, device=self.device, requires_grad=True)
        bsz = len(views)
        max_len = max(len(v["ids"]) for v in views)
        x = torch.full((bsz, max_len), self.pad_id, dtype=torch.long, device=self.device)
        t_starts: list[int] = []
        t_ends: list[int] = []
        valid_lens: list[int] = []
        owners: list[int] = []
        positions: list[int] = []
        gold: list[int] = []

        for i, v in enumerate(views):
            n = len(v["ids"])
            x[i, :n] = torch.tensor(v["ids"], dtype=torch.long, device=self.device)
            t_starts.append(int(v["t_start"]))
            t_ends.append(int(v["t_end"]))
            valid_lens.append(int(v["valid_len"]))
            for pos, g in zip(v["targets"], v["gold"]):
                if pos >= self.spec.shift:
                    owners.append(i)
                    positions.append(pos - self.spec.shift)
                    gold.append(g)

        idx = torch.arange(max_len, device=self.device)
        pos_ids = idx[None, :].expand(bsz, -1)
        mask = build_single_stream_reverse_mask(
            t_starts, t_ends, valid_lens, max_len, BLOCK_SIZE, device=self.device
        )

        h = self._run_backbone(x, pos_ids, mask)
        core = _unwrap_core(self.model)
        o_t = torch.tensor(owners, dtype=torch.long, device=self.device)
        p_t = torch.tensor(positions, dtype=torch.long, device=self.device)
        g_t = torch.tensor(gold, dtype=torch.long, device=self.device)
        logits = core.lm_head(h[o_t, p_t]).float()
        return per_view_ce_loss(logits, g_t, o_t, num_views=bsz)

    def _stop_token_ids(self) -> set[int]:
        stops: set[int] = set()
        eos = getattr(self.model.generation_config, "eos_token_id", None)
        if isinstance(eos, list):
            stops.update(int(x) for x in eos if x is not None)
        elif eos is not None:
            stops.add(int(eos))
        if self.tokenizer.eos_token_id is not None:
            stops.add(int(self.tokenizer.eos_token_id))
        if self.model_type == "llada":
            re_id = self.tokenizer.convert_tokens_to_ids("<|role_end|>")
            unk_id = self.tokenizer.unk_token_id
            if re_id is not None and re_id >= 0 and re_id != unk_id:
                stops.add(int(re_id))
        return stops

    @torch.inference_mode()
    def generate_greedy(
        self,
        question: str,
        max_new_tokens: int = 64,
        seed: int = 3407,
        use_kv_cache: bool = True,
        confidence_threshold: float = 0.85,
    ) -> str:
        """Decode one prompt using the backbone's block-32 greedy procedure."""
        self.model.eval()
        torch.manual_seed(seed)
        pre_ids = format_user_prompt(self.tokenizer, self.model_type, question)
        stops = self._stop_token_ids()

        if self.model_type == "fast":
            if not use_kv_cache:
                return self._fast_generate_nocache(pre_ids, max_new_tokens=max_new_tokens, stops=stops)
            core = _unwrap_core(self.model)
            x = torch.tensor([pre_ids], dtype=torch.long, device=self.device)
            n = x.shape[1]
            gen_len = BLOCK_SIZE * math.ceil(((n % BLOCK_SIZE) + max_new_tokens) / BLOCK_SIZE)
            out = core.generate(
                x,
                tokenizer=self.tokenizer,
                max_new_tokens=gen_len,
                block_size=BLOCK_SIZE,
                small_block_size=8,
                threshold=0.9,
                temperature=0.0,
            )
            gen_ids = out[0, n : n + max_new_tokens].tolist()
            end = next((i for i, v in enumerate(gen_ids) if v in stops), len(gen_ids))
            return self.tokenizer.decode(gen_ids[:end], skip_special_tokens=True)

        if self.model_type == "sdar":
            return self._sdar_block32_greedy_decode(
                pre_ids,
                max_new_tokens=max_new_tokens,
                stops=stops,
                confidence_threshold=confidence_threshold,
            )

        return self._llada_block32_greedy_decode(
            [pre_ids],
            max_new_tokens=max_new_tokens,
            stops=stops,
        )[0]

    @torch.inference_mode()
    def _fast_generate_nocache(
        self,
        pre_ids: list[int],
        max_new_tokens: int,
        stops: set[int],
        small_block_size: int = 8,
        threshold: float = 0.9,
    ) -> str:
        """Run Fast-dLLM v2 greedy decoding with prefix recomputation."""
        core = _unwrap_core(self.model)
        x = torch.tensor([pre_ids], dtype=torch.long, device=self.device)
        orig_len = x.shape[1]
        gen_len = BLOCK_SIZE * math.ceil(((orig_len % BLOCK_SIZE) + max_new_tokens) / BLOCK_SIZE)
        num_blocks = gen_len // BLOCK_SIZE
        num_small_blocks = BLOCK_SIZE // small_block_size

        def _has_resolved_stop(seq: torch.Tensor, start_pos: int) -> bool:
            if not stops:
                return False
            tail_list = seq[0, start_pos:].tolist()
            stop_idx = next((i for i, tok in enumerate(tail_list) if tok in stops), None)
            if stop_idx is None:
                return False
            return self.mask_id not in tail_list[:stop_idx]

        if orig_len > BLOCK_SIZE and orig_len % BLOCK_SIZE == 0:
            out = core.forward(input_ids=x, use_cache=False, block_size=BLOCK_SIZE)
            x = torch.cat([x, out.logits[:, -1:, :].argmax(dim=-1)], dim=1)

        for _ in range(num_blocks):
            if any(v in stops for v in x[0, orig_len:].tolist()):
                break
            prompt_len = x.shape[1]
            fill_len = BLOCK_SIZE - (prompt_len % BLOCK_SIZE)
            x_t = torch.cat(
                [x, torch.full((1, fill_len), self.mask_id, device=self.device, dtype=torch.long)],
                dim=1,
            )
            for _blk_step in range(BLOCK_SIZE + 1):
                if _has_resolved_stop(x_t, prompt_len):
                    break
                if (x_t[:, -BLOCK_SIZE:] == self.mask_id).sum() == 0:
                    out = core.forward(input_ids=x_t, use_cache=False, block_size=BLOCK_SIZE)
                    x_t = torch.cat([x_t, out.logits[:, -1:, :].argmax(dim=-1)], dim=1)
                    break
                for sb in range(num_small_blocks):
                    start = -BLOCK_SIZE + sb * small_block_size
                    end = None if (sb + 1) * small_block_size == BLOCK_SIZE else -BLOCK_SIZE + (sb + 1) * small_block_size
                    for _sb_step in range(small_block_size + 1):
                        mask_blk = x_t[:, -BLOCK_SIZE:] == self.mask_id
                        if mask_blk[:, start:end].sum() == 0 or _has_resolved_stop(x_t, prompt_len):
                            break
                        out = core.forward(input_ids=x_t, use_cache=False, block_size=BLOCK_SIZE)
                        logits_blk = out.logits[:, -BLOCK_SIZE:, :]
                        logits_blk = torch.cat([logits_blk[:, :1, :], logits_blk[:, :-1, :]], dim=1)
                        logits = logits_blk[:, start:end].clone()
                        logits[..., self.mask_id] = -float("inf")
                        probs = F.softmax(logits, dim=-1)
                        x_1 = logits.argmax(dim=-1)
                        x1_p = probs.gather(dim=-1, index=x_1.unsqueeze(-1)).squeeze(-1)
                        x1_p = torch.where(mask_blk[:, start:end], x1_p, torch.tensor(-float("inf"), device=self.device, dtype=x1_p.dtype))
                        unmask = (x1_p > threshold)
                        unmask[0, int(x1_p[0].argmax().item())] = True
                        unmask = unmask & mask_blk[:, start:end]
                        if not unmask.any():
                            break
                        x_t[:, start:end][unmask] = x_1[unmask]
            x = x_t

        gen_ids = x[0, orig_len : orig_len + max_new_tokens].tolist()
        end = next((i for i, v in enumerate(gen_ids) if v in stops), len(gen_ids))
        return self.tokenizer.decode(gen_ids[:end], skip_special_tokens=True)

    @torch.inference_mode()
    def _sdar_block32_greedy_decode(
        self,
        pre_ids: list[int],
        max_new_tokens: int,
        stops: set[int],
        confidence_threshold: float = 0.85,
    ) -> str:
        """Unmask SDAR tokens on the global block-32 grid."""
        core = _unwrap_core(self.model)
        prompt_len = len(pre_ids)
        num_blocks = (prompt_len + max_new_tokens + BLOCK_SIZE - 1) // BLOCK_SIZE
        total_len = num_blocks * BLOCK_SIZE
        pos_all = torch.arange(total_len, device=self.device).unsqueeze(0)
        x = torch.full((1, total_len), self.mask_id, dtype=torch.long, device=self.device)
        x[0, :prompt_len] = torch.tensor(pre_ids, dtype=torch.long, device=self.device)
        prefill_blocks = prompt_len // BLOCK_SIZE

        for blk in range(prefill_blocks, num_blocks):
            cur_start = blk * BLOCK_SIZE
            cur_end = (blk + 1) * BLOCK_SIZE
            grid = torch.arange(cur_end, device=self.device) // BLOCK_SIZE
            full_mask = (grid[:, None] >= grid[None, :]).unsqueeze(0).unsqueeze(0)
            full_pos = pos_all[:, :cur_end]

            for _ in range(BLOCK_SIZE + 1):
                cur_x = x[:, cur_start:cur_end]
                mask_idx = cur_x == self.mask_id
                if mask_idx.sum() == 0:
                    break
                h = self._run_backbone(x[:, :cur_end], full_pos, full_mask)
                logits = core.lm_head(h[:, cur_start:cur_end, :]).float()
                logits[..., self.mask_id] = -float("inf")
                probs = F.softmax(logits, dim=-1)
                x0 = logits.argmax(dim=-1)
                x0_p = probs.gather(dim=-1, index=x0.unsqueeze(-1)).squeeze(-1)
                conf = torch.where(mask_idx, x0_p, torch.tensor(-float("inf"), device=self.device))
                transfer = (conf >= confidence_threshold) & mask_idx
                if transfer.sum() == 0:
                    best = int(conf[0].argmax().item())
                    transfer[0, best] = True
                x[:, cur_start:cur_end] = torch.where(transfer, x0, cur_x)

            if any(v in stops for v in x[0, prompt_len:cur_end].tolist()):
                break

        gen_ids = x[0, prompt_len : prompt_len + max_new_tokens].tolist()
        end = next((i for i, v in enumerate(gen_ids) if v in stops), len(gen_ids))
        return self.tokenizer.decode(gen_ids[:end], skip_special_tokens=True)

    @torch.inference_mode()
    def generate_batch_greedy(
        self,
        questions: list[str],
        max_new_tokens: int = 64,
        batch_size: int = 8,
        seed: int = 3407,
        use_kv_cache: bool = True,
    ) -> list[str]:
        """Length-sorted batched block-32 greedy decoding (with OOM backoff for LLaDA2.0-mini)."""
        if self.model_type != "llada" or batch_size <= 1:
            return [
                self.generate_greedy(
                    q, max_new_tokens=max_new_tokens, seed=seed + i, use_kv_cache=use_kv_cache
                )
                for i, q in enumerate(questions)
            ]
        self.model.eval()
        torch.manual_seed(seed)
        pres = [format_user_prompt(self.tokenizer, self.model_type, q) for q in questions]
        stops = self._stop_token_ids()
        order = sorted(range(len(pres)), key=lambda i: len(pres[i]))
        results = [""] * len(pres)
        ptr = 0
        max_bs_cap = batch_size
        while ptr < len(pres):
            cur_bs = min(max_bs_cap, len(pres) - ptr)
            while True:
                idxs = order[ptr : ptr + cur_bs]
                chunk = [pres[i] for i in idxs]
                try:
                    txts = self._llada_block32_greedy_decode(
                        chunk,
                        max_new_tokens=max_new_tokens,
                        stops=stops,
                    )
                    break
                except torch.OutOfMemoryError:
                    gc.collect()
                    torch.cuda.empty_cache()
                    if cur_bs > 1:
                        cur_bs = max(1, cur_bs // 2)
                        max_bs_cap = min(max_bs_cap, cur_bs)
                        continue
                    raise
            for orig_i, txt in zip(idxs, txts):
                results[orig_i] = txt
            ptr += len(idxs)
        return results

    @torch.inference_mode()
    def _llada_block32_greedy_decode(
        self,
        pres: list[list[int]],
        max_new_tokens: int,
        stops: set[int],
    ) -> list[str]:
        """Unmask one token per iteration and sequence for LLaDA2.0-mini."""
        core = _unwrap_core(self.model)
        bsz = len(pres)
        ids = [list(p) for p in pres]
        gen: list[list[int]] = [[] for _ in range(bsz)]
        active = [True] * bsz
        n_blocks = math.ceil(max_new_tokens / BLOCK_SIZE)

        for blk_iter in range(n_blocks):
            act_rows = [b for b in range(bsz) if active[b]]
            if not act_rows:
                break
            width = min(BLOCK_SIZE, max_new_tokens - blk_iter * BLOCK_SIZE)
            starts = {}
            todos = {}
            for b in act_rows:
                starts[b] = len(ids[b])
                ids[b].extend([self.mask_id] * width)
                todos[b] = list(range(starts[b], starts[b] + width))

            k = len(act_rows)
            max_l = max(len(ids[b]) for b in act_rows)
            idx = torch.arange(max_l, device=self.device)
            base_vis = (idx[:, None] // BLOCK_SIZE) >= (idx[None, :] // BLOCK_SIZE)
            bool_mask = torch.zeros((k, 1, max_l, max_l), dtype=torch.bool, device=self.device)
            for r_i, b in enumerate(act_rows):
                st = starts[b]
                cur_l = st + width
                vis = base_vis.clone()
                vis[:st, st:] = False
                vis[st:cur_l, :cur_l] = True
                if cur_l < max_l:
                    vis[:, cur_l:] = False
                    vis[cur_l:, :] = False
                    vis[cur_l:, cur_l:] = True
                bool_mask[r_i, 0] = vis
            pos = idx[None, :].expand(k, -1)

            for _ in range(width):
                batch_inp = [ids[b] + [self.pad_id] * (max_l - len(ids[b])) for b in act_rows]
                inp = torch.tensor(batch_inp, dtype=torch.long, device=self.device)
                h = self._run_backbone(inp, pos, bool_mask)
                for r_i, b in enumerate(act_rows):
                    td = todos[b]
                    if not td:
                        continue
                    z = core.lm_head(h[r_i, td]).float()
                    z[:, self.mask_id] = -float("inf")
                    v, tok = z.max(dim=-1)
                    log_conf = v - z.logsumexp(dim=-1)
                    best_j = int(torch.argsort(log_conf, descending=True, stable=True)[0].item())
                    ids[b][td[best_j]] = int(tok[best_j].item())
                    td.pop(best_j)

            for b in act_rows:
                piece = ids[b][starts[b] : starts[b] + width]
                gen[b].extend(piece)
                if any(v in stops for v in piece):
                    active[b] = False

        out = []
        for b in range(bsz):
            end = next((i for i, v in enumerate(gen[b]) if v in stops), len(gen[b]))
            out.append(self.tokenizer.decode(gen[b][:end], skip_special_tokens=True))
        return out

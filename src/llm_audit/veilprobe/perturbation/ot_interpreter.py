from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable, List, Optional, Tuple

import torch
from transformers import GenerationConfig


def chunked_indices(n_total: int, n: int) -> Iterable[List[int]]:
    """Yield index chunks of size n."""
    cur = 0
    while cur < n_total:
        nxt = min(n_total, cur + n)
        yield list(range(cur, nxt))
        cur = nxt


@dataclass
class OTInterpreterConfig:
    """Config for OT-based token saliency.

    This file is a lightweight port of VeilProbe-main/key_perturb/interpreter.py.

    The user requested runtime-oriented approximations:
    - beams_batch_size == num_beams
    - num_beams: 8 (from 16)
    - num_new_tokens: 16 (from 32)
    - preselect_k: only compute OT-mask scores for K candidate tokens

    These approximations preserve the *structure* of VeilProbe (mask + distance),
    while reducing compute by an order of magnitude.
    """

    # generation
    num_beams: int = 8
    num_new_tokens: int = 16
    beams_batch_size: int = 8

    # candidate pre-selection (0 => disabled)
    preselect_k: int = 32

    # saliency selection
    topp: float = 0.9
    topk: int = 50

    # OT
    distance: str = "optimal_transport"  # optimal_transport | kl_divergence | l2_distance
    ipot_beta: float = 0.5
    ipot_max_iter: int = 50
    ipot_L: int = 1

    def __post_init__(self) -> None:
        self.num_beams = int(self.num_beams)
        self.num_new_tokens = int(self.num_new_tokens)
        self.beams_batch_size = int(self.beams_batch_size)
        self.preselect_k = int(self.preselect_k)

        self.topp = float(self.topp)
        self.topk = int(self.topk)

        self.distance = str(self.distance)
        self.ipot_beta = float(self.ipot_beta)
        self.ipot_max_iter = int(self.ipot_max_iter)
        self.ipot_L = int(self.ipot_L)

        # A1: run all beams in one forward whenever possible.
        if self.beams_batch_size <= 0 or self.beams_batch_size < self.num_beams:
            self.beams_batch_size = self.num_beams


class OTInterpreter:
    def __init__(
        self,
        model,
        tokenizer,
        unknown_token_id: Optional[int] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = device or (next(model.parameters()).device if hasattr(model, "parameters") else torch.device("cpu"))

        # unknown token for masking; fallback to unk/pad/eos/0
        if unknown_token_id is not None:
            self.unknown_token_id = int(unknown_token_id)
        else:
            if getattr(tokenizer, "unk_token_id", None) is not None:
                self.unknown_token_id = int(tokenizer.unk_token_id)
            elif getattr(tokenizer, "pad_token_id", None) is not None:
                self.unknown_token_id = int(tokenizer.pad_token_id)
            elif getattr(tokenizer, "eos_token_id", None) is not None:
                self.unknown_token_id = int(tokenizer.eos_token_id)
            else:
                self.unknown_token_id = 0

    @staticmethod
    def kl_divergence(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        p = torch.clamp(p, min=1e-12)
        q = torch.clamp(q, min=1e-12)
        return (p * (torch.log(p) - torch.log(q))).sum()

    @staticmethod
    def l2_distance(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        return torch.norm(p - q, p=2)

    @staticmethod
    def _pairwise_cost(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        # proxy cost matrix (efficient)
        return torch.abs(p[:, None] - q[None, :])

    @staticmethod
    def _ipot_torch(
        a: torch.Tensor,
        b: torch.Tensor,
        C: torch.Tensor,
        beta: float = 0.5,
        max_iter: int = 50,
        L: int = 1,
        return_map: bool = True,
        return_loss: bool = False,
    ) -> Any:
        m, n = C.shape
        sigma = torch.ones(n, device=C.device, dtype=C.dtype) / n
        T = torch.ones((m, n), device=C.device, dtype=C.dtype)
        A = torch.exp(-C / beta)

        losses: List[torch.Tensor] = []

        for _ in range(max_iter):
            Q = A * T
            for _ in range(L):
                delta = a / torch.clamp(Q @ sigma, min=1e-12)
                sigma = b / torch.clamp(Q.t() @ delta, min=1e-12)
            T = (delta[:, None] * Q) * sigma[None, :]
            if return_loss:
                losses.append((T * C).sum())

        if return_map and return_loss:
            return T, losses
        if return_map:
            return T
        if return_loss:
            return losses
        return None

    def optimal_transport(
        self,
        p: torch.Tensor,
        q: torch.Tensor,
        topp: float = 0.9,
        topk: int = 50,
        ipot_beta: float = 0.5,
        ipot_max_iter: int = 50,
        ipot_L: int = 1,
    ) -> torch.Tensor:
        # prune by topk then topp
        def _prune(x: torch.Tensor) -> torch.Tensor:
            k = min(int(topk), x.numel())
            vals, _ = torch.topk(x, k=k)
            vals = torch.clamp(vals, min=1e-12)
            vals = vals / vals.sum()
            cdf = torch.cumsum(vals, dim=0)
            keep = cdf <= float(topp)
            if keep.any():
                vals = vals[keep]
            else:
                vals = vals[:1]
            vals = vals / vals.sum()
            return vals

        p1 = _prune(p)
        q1 = _prune(q)

        C = self._pairwise_cost(p1, q1)
        T, ot_loss = self._ipot_torch(
            p1,
            q1,
            C,
            beta=float(ipot_beta),
            max_iter=int(ipot_max_iter),
            L=int(ipot_L),
            return_map=True,
            return_loss=True,
        )
        _ = T
        return ot_loss[-1]

    def _generate_wrapper(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        gen_cfg: GenerationConfig,
        a_position_to_mask: Optional[int] = None,
    ) -> torch.Tensor:
        input_ids = input_ids.clone()
        attention_mask = attention_mask.clone()

        # IMPORTANT (paper-aligned + bug fix):
        # Mask by replacing token id; DO NOT zero-out attention_mask.
        # Setting attention_mask=0 changes the model's perceived input length
        # and can create empty logits slices (IndexError downstream).
        if a_position_to_mask is not None:
            a = int(a_position_to_mask)
            if 0 <= a < input_ids.shape[-1]:
                input_ids[:, a] = self.unknown_token_id

        with torch.no_grad():
            return self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                generation_config=gen_cfg,
            )

    def _compute_prob_distribution(
        self,
        generate_ids: torch.Tensor,
        a_position_to_mask: Optional[int],
        beams_batch_size: int,
        input_token_num: int,
    ) -> torch.Tensor:
        generate_ids = generate_ids.clone()

        # Keep attention mask as ones (no padding in generate_ids).
        attention_mask = torch.ones_like(generate_ids)

        if a_position_to_mask is not None:
            a = int(a_position_to_mask)
            if 0 <= a < generate_ids.shape[-1]:
                generate_ids[:, a] = self.unknown_token_id

        probas_list: List[torch.Tensor] = []
        bs = int(beams_batch_size) if beams_batch_size and beams_batch_size > 0 else int(generate_ids.shape[0])

        for block in chunked_indices(int(generate_ids.shape[0]), bs):
            block_ids = generate_ids[block]
            block_attn = attention_mask[block]
            with torch.no_grad():
                outputs = self.model(input_ids=block_ids, attention_mask=block_attn)
                # keep only positions from (input_len-1) onward (gen_len+1 positions)
                logits = outputs.logits[:, (int(input_token_num) - 1) :, :]
                probas_list.append(torch.softmax(logits, dim=-1))
                del outputs

        return torch.cat(probas_list, dim=0)

    @staticmethod
    def _get_jth_token_prob_and_seq_prob(
        generate_ids: torch.Tensor,
        probas: torch.Tensor,
        input_token_num: int,
        unknown_token_id: int = 0,
        normalize: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # probas is already sliced to positions [(input_len-1):] => (B, gen_len+1, vocab)
        new_token_probas = probas

        generate_ids_slice = generate_ids[:, int(input_token_num) :]
        B = int(new_token_probas.shape[0])

        # If generation produced 0 new tokens, treat sequence prob as 1.
        if generate_ids_slice.numel() == 0:
            probs_sequences = torch.ones((B,), device=probas.device, dtype=new_token_probas.dtype)
            token_j_prob = (probs_sequences[:, None] * new_token_probas[:, -1, :]).sum(0)
            if normalize:
                token_j_prob = token_j_prob / torch.clamp(token_j_prob.sum(), min=1e-12)
            return token_j_prob, probs_sequences

        sequence_range = torch.arange(B, device=probas.device)
        token_range = torch.arange(generate_ids_slice.shape[-1], device=probas.device)

        selected_probas = new_token_probas[
            sequence_range[:, None],
            token_range,
            generate_ids_slice,
        ].clone()

        selected_probas[generate_ids_slice == int(unknown_token_id)] = 1.0
        probs_sequences = torch.prod(selected_probas, dim=1)

        token_j_prob = (probs_sequences[:, None] * new_token_probas[:, -1, :]).sum(0)
        if normalize:
            token_j_prob = token_j_prob / torch.clamp(token_j_prob.sum(), min=1e-12)

        return token_j_prob, probs_sequences

    def _grad_preselect_positions(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        k: int,
    ) -> List[int]:
        """Cheap candidate preselection via embedding-gradient norms.

        Runs 1 forward + 1 backward to rank tokens, then keeps top-k.
        This is an approximation used only to reduce the number of OT-mask calls.
        """
        k = int(k)
        if k <= 0:
            return list(range(int(input_ids.shape[-1])))

        # Prevent accidental accumulation
        try:
            self.model.zero_grad(set_to_none=True)
        except Exception:
            self.model.zero_grad()

        emb_layer = self.model.get_input_embeddings()

        with torch.enable_grad():
            emb = emb_layer(input_ids)
            emb.retain_grad()
            emb.requires_grad_(True)

            outputs = self.model(inputs_embeds=emb, attention_mask=attention_mask)
            logits = outputs.logits

            # Use last non-pad token as the anchor position
            if attention_mask is not None:
                last_idx = int(attention_mask.sum(dim=1).max().item()) - 1
                last_idx = max(0, min(last_idx, logits.shape[1] - 1))
            else:
                last_idx = logits.shape[1] - 1

            next_logits = logits[:, last_idx, :]
            probs = torch.softmax(next_logits, dim=-1)
            entropy = -(probs * torch.log(torch.clamp(probs, min=1e-12))).sum()
            entropy.backward()

            g = emb.grad.norm(dim=-1).squeeze(0)  # (seq_len,)
            if attention_mask is not None:
                g = g * attention_mask.squeeze(0).to(g.dtype)

            k = min(k, int(g.numel()))
            _, idx = torch.topk(g, k=k, largest=True)
            return [int(x) for x in idx.detach().tolist()]

    def interpret_ours(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, cfg: OTInterpreterConfig) -> List[float]:
        distance = str(cfg.distance)
        if distance not in ("optimal_transport", "kl_divergence", "l2_distance"):
            raise ValueError(f"Unsupported distance: {distance}")

        p_len = int(input_ids.shape[-1])

        gen_cfg = GenerationConfig(
            num_beams=int(cfg.num_beams),
            num_return_sequences=int(cfg.num_beams),
            max_new_tokens=int(cfg.num_new_tokens),
            do_sample=False,
            early_stopping=False,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )

        # baseline distribution
        generate_ids = self._generate_wrapper(input_ids, attention_mask, gen_cfg, a_position_to_mask=None)
        probas = self._compute_prob_distribution(
            generate_ids,
            a_position_to_mask=None,
            beams_batch_size=int(cfg.beams_batch_size),
            input_token_num=p_len,
        )
        pj, _ = self._get_jth_token_prob_and_seq_prob(
            generate_ids,
            probas,
            input_token_num=p_len,
            unknown_token_id=self.unknown_token_id,
            normalize=True,
        )

        # Candidate positions (B3)
        positions = list(range(p_len))
        if int(cfg.preselect_k) > 0 and int(cfg.preselect_k) < p_len:
            try:
                positions = self._grad_preselect_positions(input_ids, attention_mask, k=int(cfg.preselect_k))
                positions = sorted({int(x) for x in positions if 0 <= int(x) < p_len})
            except Exception:
                # If grad preselect fails for any reason, fall back safely.
                positions = list(range(p_len))

        scores: List[float] = [0.0] * p_len

        for a in positions:
            generate_ids_mask = self._generate_wrapper(input_ids, attention_mask, gen_cfg, a_position_to_mask=a)
            probas_mask = self._compute_prob_distribution(
                generate_ids_mask,
                a_position_to_mask=a,
                beams_batch_size=int(cfg.beams_batch_size),
                input_token_num=p_len,
            )
            pj_a, _ = self._get_jth_token_prob_and_seq_prob(
                generate_ids_mask,
                probas_mask,
                input_token_num=p_len,
                unknown_token_id=self.unknown_token_id,
                normalize=True,
            )

            if distance == "optimal_transport":
                d = self.optimal_transport(
                    pj_a,
                    pj,
                    topp=float(cfg.topp),
                    topk=int(cfg.topk),
                    ipot_beta=float(cfg.ipot_beta),
                    ipot_max_iter=int(cfg.ipot_max_iter),
                    ipot_L=int(cfg.ipot_L),
                )
            elif distance == "kl_divergence":
                d = self.kl_divergence(pj_a, pj)
            else:
                d = self.l2_distance(pj_a, pj)

            scores[a] = float(d.detach().cpu() if torch.is_tensor(d) else float(d))

        return scores

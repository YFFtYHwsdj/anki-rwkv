"""Chronological, differentiable replay of the pinned two-head release.

A layer's answer recurrence is an affine map of its previous entity matrix.
A segmented prefix scan over those maps batches the long recurrence on Metal.
Each query uses exactly the same incoming state as its paired answer.
"""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .text_backbone import _model, _package


class TextRWKV(nn.Module):
    def __init__(self):
        super().__init__()
        ref = _model(_package())  # Includes release hash checks; never fetches.
        self.spec, self.c = ref.spec, ref.c
        for name, array in ref.w.items():
            module = self
            *path, leaf = name.split(".")
            for part in path:
                if not hasattr(module, part):
                    module.add_module(part, nn.Module())
                module = getattr(module, part)
            module.register_parameter(leaf, nn.Parameter(torch.tensor(array)))
        # Keep the release adapter initialization order before replacing the projection.
        input_width = 64
        latent_width = getattr(self.features2card, "3").weight.shape[0]
        self.hash_projection = nn.Linear(
            input_width, latent_width, bias=False, dtype=torch.float32
        )
        nn.init.zeros_(self.hash_projection.weight)
        mask = torch.zeros(92, dtype=torch.bool)
        mask[self.spec["zero_features"]] = True
        self.register_buffer("zero_features", mask, persistent=False)

    @staticmethod
    def _linear(x, module):
        return F.linear(x, module.weight, getattr(module, "bias", None))

    def _norm(self, x, module):
        return F.layer_norm(
            x, (x.size(-1),), module.weight, module.bias, self.c["layer_norm_eps"]
        )


def _take(values, index):
    return (
        values.flatten(0, 1).index_select(0, index.flatten()).unflatten(0, index.shape)
    )


def _mask(mask, values):
    return mask.reshape(*mask.shape, *((1,) * (values.ndim - mask.ndim)))


@dataclass(frozen=True)
class LayerState:
    matrix: torch.Tensor
    shift: torch.Tensor
    channel_shift: torch.Tensor | None

    def detach(self):
        return LayerState(
            self.matrix.detach(),
            self.shift.detach(),
            None if self.channel_shift is None else self.channel_shift.detach(),
        )


@dataclass(frozen=True)
class ReplayState:
    layers: tuple
    curve: torch.Tensor
    cards_seen: np.ndarray
    users_seen: np.ndarray
    streams: tuple

    def detach(self):
        return ReplayState(
            tuple(layer.detach() for layer in self.layers),
            self.curve.detach(),
            self.cards_seen,
            self.users_seen,
            self.streams,
        )

    def restore_streams(self, reference_state, stream_ids):
        if (
            self.streams != reference_state.streams
            or not np.array_equal(self.cards_seen, reference_state.cards_seen)
            or not np.array_equal(self.users_seen, reference_state.users_seen)
        ):
            raise ValueError("stream restoration requires the same replay layout")
        layers = tuple(
            reference if stream in stream_ids else current
            for stream, current, reference in zip(
                self.streams, self.layers, reference_state.layers
            )
        )
        return ReplayState(
            layers, self.curve, self.cards_seen, self.users_seen, self.streams
        )


class EntityChain:
    """Precompute sparse entity links on CPU, independently of model weights."""

    def __init__(self, entities, seen, device):
        batch, steps = entities.shape
        old_width = seen.shape[1]
        self.width = max(old_width, int(entities.max()) + 1, 1)
        self.seen = np.pad(seen, ((0, 0), (0, self.width - old_width)))
        ids = entities.clip(0)
        last = np.full((batch, self.width), -1, dtype=np.int64)
        previous = np.full_like(entities, -1)
        for b, row in enumerate(entities):
            for t, entity in enumerate(row):
                if entity >= 0:
                    previous[b, t] = last[b, entity]
                    last[b, entity] = t
        rows = np.arange(batch)[:, None]
        saved = (entities >= 0) & self.seen[rows, ids]
        self.seen |= last >= 0

        def tensor(value):
            return torch.as_tensor(value, device=device)

        self.has_local = tensor(previous >= 0)
        self.has_prior = tensor((previous >= 0) | saved)
        self.local = tensor(rows * steps + previous.clip(0))
        self.external = tensor(rows * self.width + ids)
        keep = last >= 0
        self.latest = tensor((rows * steps + last)[keep])
        self.dest = tensor(np.flatnonzero(keep))
        self.ancestors = []
        ancestor = previous
        while (ancestor >= 0).any():
            self.ancestors.append(
                (tensor(rows * steps + ancestor.clip(0)), tensor(ancestor >= 0))
            )
            ancestor = np.where(ancestor >= 0, ancestor[rows, ancestor.clip(0)], -1)

    def expand(self, carry, template):
        batch = template.size(0)
        if carry is None:
            return template.new_zeros(batch, self.width, *template.shape[2:])
        extra = self.width - carry.size(1)
        if extra:
            carry = torch.cat(
                (carry, carry.new_zeros(batch, extra, *carry.shape[2:])), dim=1
            )
        return carry

    def previous(self, values, external):
        return torch.where(
            _mask(self.has_local, values), _take(values, self.local), external
        )

    def shifts(self, x, carry):
        answer = x[:, :, 1]
        carry = self.expand(carry, answer)
        previous = self.previous(answer, _take(carry, self.external)).unsqueeze(2)
        return torch.where(_mask(self.has_prior, x), previous, x), self.commit(
            carry, answer
        )

    def commit(self, carry, answers):
        next_state = carry.flatten(0, 1).index_copy(
            0, self.dest, answers.flatten(0, 1).index_select(0, self.latest)
        )
        return next_state.unflatten(0, carry.shape[:2])

    def matrices(self, k, kb, v, w, carry):
        # Work in [batch, review, branch, head, value, key] order.
        ka, kba, va, wa = (value[:, :, 1] for value in (k, kb, v, w))
        transform = wa.diag_embed() - ka.unsqueeze(-1) * kba.unsqueeze(-2)
        write = va.unsqueeze(-1) * kba.unsqueeze(-2)
        carry = self.expand(carry, write)
        external = _take(carry, self.external)
        # Only roots apply carry. All other incoming states come from an earlier answer.
        write = write + torch.where(
            _mask(self.has_local, write), 0.0, external @ transform
        )
        for depth, (index, valid) in enumerate(self.ancestors):
            write = torch.where(
                _mask(valid, write), _take(write, index) @ transform + write, write
            )
            if depth + 1 < len(self.ancestors):
                transform = torch.where(
                    _mask(valid, transform),
                    _take(transform, index) @ transform,
                    transform,
                )
        old = self.previous(write, external)
        kq, kbq, vq, wq = (value[:, :, 0] for value in (k, kb, v, w))
        projected = (old * kq.unsqueeze(-2)).sum(-1)
        query = old * wq.unsqueeze(-2) + (vq - projected).unsqueeze(-1) * kbq.unsqueeze(
            -2
        )
        return torch.stack((query, write), dim=2), self.commit(carry, write)


class LongTextRWKV(TextRWKV):
    """Batched review chunks. Card IDs are lane-local, with -1 denoting padding."""

    def __init__(self, embedding_dim):
        super().__init__()
        width = self.hash_projection.out_features
        self.hash_projection = nn.Linear(embedding_dim, width, bias=False)
        self.query_curve = nn.Linear(width, 1, bias=False)
        nn.init.zeros_(self.hash_projection.weight)
        nn.init.zeros_(self.query_curve.weight)
        self.active_streams = tuple(i for i, _ in self.spec["layer_steps"])

    def _mix(self, mixer, x, chain, old, heads, v0):
        batch, steps, _, width = x.shape
        shape = (batch, steps, 2, heads, width // heads)
        linear = self._linear
        xl = self._norm(x, mixer.layer_norm)
        shifted, shift = chain.shifts(xl, None if old is None else old.shift)
        r, k, v, d, a, g, ks, vs = torch.lerp(
            xl.flatten(1, 2), shifted.flatten(1, 2), mixer.rkvdag_lerp
        ).unbind()
        r = linear(r, mixer.W_r).reshape(shape)
        k = linear(k, mixer.W_k).reshape(shape)
        if v0 is None:
            v = v0 = linear(v, mixer.W_v)
        else:
            mix = linear(
                linear(v, mixer.v_lora_simple.A), mixer.v_lora_simple.B_and_lamb
            ).sigmoid()
            v = torch.lerp(linear(v, mixer.W_v), v0, mix)
        a = linear(
            linear(a, mixer.a_lora_simple.A), mixer.a_lora_simple.B_and_lamb
        ).sigmoid()
        g = linear(linear(g, mixer.lora_A_g).sigmoid(), mixer.lora_B_g).reshape_as(x)
        d = linear(linear(d, mixer.d_lora_mlp.A).tanh(), mixer.d_lora_mlp.B_and_lamb)
        w = (
            (-(-0.5 - F.softplus(-d, threshold=self.c["softplus_threshold"])).exp())
            .exp()
            .reshape(shape)
        )
        k = linear(ks, mixer.k_scale_linear).sigmoid().reshape(shape[:-1]).unsqueeze(
            -1
        ) * F.normalize(k, dim=-1, eps=self.c["normalize_eps"])
        v = linear(vs, mixer.v_scale_linear).sigmoid().reshape(shape[:-1]).unsqueeze(
            -1
        ) * F.normalize(v.reshape(shape), dim=-1, eps=self.c["normalize_eps"])
        kb = k * a.reshape(shape)

        matrices, matrix = chain.matrices(
            k, kb, v, w, None if old is None else old.matrix
        )
        out = (matrices * r.unsqueeze(-2)).sum(-1).reshape(-1, width)
        out = F.group_norm(
            out,
            heads,
            mixer.out_group_norm.weight,
            mixer.out_group_norm.bias,
            self.c["group_norm_eps"],
        ).reshape_as(x)
        bonus = ((r * mixer.bonus * kb).sum(-1, keepdim=True) * v).reshape_as(x)
        return x + linear(g * (out + bonus), mixer.W_o), v0, matrix, shift

    def _heads(self, h, chain, carry, elapsed):
        answer, query = h[:, :, 1], h[:, :, 0]
        carry = chain.expand(carry, answer)
        prior = chain.previous(answer, _take(carry, chain.external))
        linear = self._linear
        hw = linear(prior, getattr(self.head_w, "0")).relu()
        hw = linear(
            self._norm(hw, getattr(self.head_w, "2")), getattr(self.head_w, "4")
        )
        w = F.linear(hw, self.gru_w_weight, self.gru_w_bias).softmax(-1)
        cap = self.c["power_clamp"]
        s = F.linear(hw, self.gru_s_weight, self.gru_s_bias).clamp(-cap, cap).exp()
        d = F.linear(hw, self.gru_d_weight, self.gru_d_bias).clamp(-cap, cap).exp()
        dt = elapsed.clamp_min(self.c["min_elapsed_seconds"]).unsqueeze(-1)
        eps = self.c["prob_clamp"]
        recall = (w * (-d * torch.log1p(dt / (self.c["power_s_eps"] + s))).exp()).sum(
            -1
        )
        curve_logit = torch.logit(eps + (1 - 2 * eps) * recall) + eps
        curve_logit = torch.where(chain.has_prior, curve_logit, 0.0)
        logits = linear(linear(query, getattr(self.head_p, "0")).relu(), self.p_linear)
        instant = (1 - logits.softmax(-1)[..., 0]).clamp(eps, 1 - eps)
        current = (
            (curve_logit + self.query_curve(query).squeeze(-1))
            .sigmoid()
            .clamp(eps, 1 - eps)
        )
        return torch.stack((curve_logit.sigmoid(), instant, current), -1), chain.commit(
            carry, answer
        )

    def forward(self, features, cards, elapsed, embedding, state=None):
        """Return [B,T,(cached Curve, Instant, query-time Curve)] and committed state."""
        device = features.device
        entities = cards.detach().cpu().numpy()
        batch = len(entities)
        new = np.zeros((batch, 1), dtype=bool)
        card = EntityChain(entities, new if state is None else state.cards_seen, device)
        shared = EntityChain(
            np.minimum(entities, 0), new if state is None else state.users_seen, device
        )
        query = features.clone()
        query[..., 8:13] = 0
        query[..., 23] = 1
        f = (
            torch.stack((query, features), dim=2)
            .float()
            .masked_fill(self.zero_features, 0.0)
        )
        enc, linear = self.features2card, self._linear
        x = F.silu(linear(f, getattr(enc, "0")))
        x = F.silu(linear(self._norm(x, getattr(enc, "2")), getattr(enc, "3")))
        x = x + self.hash_projection(embedding).unsqueeze(2)

        v0 = [None] * len(self.spec["streams"])
        carry = []
        for step, (i, layer) in enumerate(self.spec["layer_steps"]):
            spec = self.spec["streams"][i]
            block = self.get_submodule(f"rwkv_modules.{i}.blocks.{layer}")
            old = None if state is None else state.layers[step]
            chain = card if i in (0, 2) else shared
            x, v0[i], matrix, shift = self._mix(
                block.time_mixer, x, chain, old, spec["n_heads"], v0[i]
            )
            cshift = None
            if layer not in spec["channel_mixer_stripped_layers"]:
                m = block.channel_mixer
                xl = self._norm(x, m.layer_norm)
                previous, cshift = chain.shifts(
                    xl, None if old is None else old.channel_shift
                )
                k = linear(torch.lerp(xl, previous, m.lerp_k), m.W_k)
                x = x + linear(k.relu().square(), m.W_v)
            carry.append(LayerState(matrix, shift, cshift))

        predictions, curve = self._heads(
            self._norm(x, self.prehead_norm),
            card,
            None if state is None else state.curve,
            elapsed,
        )
        valid = torch.as_tensor(entities >= 0, device=device).unsqueeze(-1)
        predictions = torch.where(valid, predictions, 0.5)
        return predictions, ReplayState(
            tuple(carry), curve, card.seen, shared.seen, self.active_streams
        )


class Capture(LongTextRWKV):
    def _heads(self, h, *args):
        self.hidden = h[:, :, 1].detach()
        return super()._heads(h, *args)

"""Forward-only repair search using measured interfaces, internal statistics and paired trials."""

from functools import lru_cache
import json
import re

import numpy as np

from experiment import budgeted_heads, head_layout
from joint import head_choices, scale_outliers, transferred_head
from patches import Patches
from proposals import peer_norms, embedding_anchor
from solve import BudgetStop, spread
from structural import structural_candidates, residual_bypass_candidates
import fewshot
from speech import ctc
from alignment import dual_encoder, metric_readout, symmetries
from calibrated import classifier_alternatives, dense_repairs, token_repairs


def sparse(original, candidate):
    values = np.clip(np.asarray(candidate, dtype=original.dtype), -1e4, 1e4)
    if values.shape != original.shape or not np.isfinite(values).all():
        return None
    indices = np.flatnonzero(values.ravel() != original.ravel()).astype(np.int32)
    return (indices, values.ravel()[indices]) if len(indices) else None


def size(edits):
    return sum(len(item[0]) for item in edits.values())


class Episode:
    def __init__(self, api, seed, max_passes):
        self.api, self.info = api, api.info
        initial = api.usage()
        if initial["edited_params"] or initial["forward_passes_used"]:
            raise ValueError("Start a fresh episode")
        self.limit = min(
            initial["max_edit_params"], int(self.info["total_params"] * 0.03)
        )
        self.cap = min(49, max_passes, initial["forward_passes_max"])
        self.store = Patches(api, self.limit)
        self.orig = self.store.original
        self.shapes = {t["name"]: tuple(t["shape"]) for t in self.info["tensors"]}
        self.kinds = {m["name"]: m["type"] for m in self.info["modules"]}
        self.rng = np.random.default_rng(seed)
        n = self.info["dev_examples"]
        fit, screen, check = np.split(
            self.rng.permutation(n), [int(0.4 * n), int(0.65 * n)]
        )
        self.fit, self.screen, self.check = (
            spread(a, 1024) for a in (fit, screen, check)
        )
        self.objective = self.info["objective"]
        if self.objective != "classification":
            self.screen = spread(
                self.screen,
                48 if self.objective in ("asr", "audio_reconstruction") else 128,
            )
            self.check = spread(self.check, 192)
        self.active, self.leader = {}, {}
        self.best, self.name = (0.0, -np.inf, 0), "received"
        self.passes = 0
        self.trace = api.trace_path()
        self.log(
            "start", mode="adaptive", seed=seed, objective=self.objective, cap=self.cap
        )

    @lru_cache(maxsize=1)
    def dev(self):
        return self.api.development()

    def log(self, event, **details):
        with self.trace.open("a") as f:
            f.write(json.dumps(dict(event=event, **details), allow_nan=False) + "\n")

    def changes(self, arrays):
        result = {}
        for name, value in arrays.items():
            part = sparse(self.orig(name), value)
            if part is not None:
                result[name] = part
        return result

    def install(self, edits):
        if size(edits) > self.limit:
            raise ValueError("Edit budget exceeded")
        changed = [
            n
            for n in self.active.keys() | edits.keys()
            if self.active.get(n) is not edits.get(n)
        ]

        def growth(n):
            return (len(edits[n][0]) if n in edits else 0) - (
                len(self.active[n][0]) if n in self.active else 0
            )

        for n in sorted(changed, key=lambda n: (growth(n), n)):
            if n in edits:
                x = self.orig(n).copy(order="C")
                ids, values = edits[n]
                x.ravel()[ids] = values
                self.api.save(n, x)
            else:
                self.api.drop(n)
        self.active = edits.copy()

    def call(self, req, ids, reserve=1):
        if (
            self.passes >= self.cap - reserve
            or self.api.usage().get("time_remaining_sec", 1500) < 12
        ):
            raise BudgetStop
        summary, data = self.api.forward(dict(req, examples=list(map(int, ids))))
        self.passes = summary["usage"]["forward_passes_used"]
        self.log("forward", number=self.passes, kind=req["type"], n=len(ids))
        return summary, data

    def read(self, ids, modules, inputs=True, reduce=False, outputs=False):
        req = dict(
            type="read",
            model="edited" if self.active else "original",
            modules=list(modules),
            module_inputs=inputs,
            outputs=outputs,
        )
        if reduce:
            req["reduce"] = "channel_stats"
        return self.call(req, ids)[1]

    def assess(self, label, edits):
        if not edits or size(edits) > self.limit:
            return None
        self.install(edits)
        s, _ = self.call(dict(type="evaluate", model="both"), self.screen)
        p = s["paired"]
        gain = p["difference_edited_minus_original"]
        value = (gain, -s["edited"].get("nll", p["standard_error"]), -size(edits))
        self.log(
            "screen",
            proposal=label,
            gain=gain,
            se=p["standard_error"],
            edited=size(edits),
        )
        if gain > 0 and value > self.best:
            self.best, self.name, self.leader = value, label, edits
        return value

    def candidate(self, c):
        if not c or not self.store.fits(c.parts):
            return {}
        arrays = {}
        for part in c.parts:
            old = self.orig(part.name)
            a = arrays.setdefault(part.name, old.copy(order="C"))
            part.apply(old, a)
        return self.changes(arrays)


def moments(ep):
    """Re-estimate downstream BN inputs after each upstream affine correction."""
    buffers = {b["name"] for b in ep.info["buffers"]}
    layers = [
        n
        for n, k in ep.kinds.items()
        if k.startswith("BatchNorm")
        and n + ".weight" in ep.shapes
        and n + ".bias" in ep.shapes
        and n + ".running_var" in buffers
    ]
    if not layers:
        return []
    edits, candidates = {}, []
    for group in np.array_split(np.array(layers), min(4, len(layers))):
        ep.install(edits)
        values = ep.read(spread(ep.fit, 32), group.tolist(), True, True)
        for n in group:
            n = str(n)
            key = n + ":in:"
            if key + "var" not in values:
                continue
            m, v = values[key + "mean"], values[key + "var"]
            mu, var = ep.orig(n + ".running_mean"), ep.orig(n + ".running_var")
            if m.shape != mu.shape:
                continue
            ratio = np.clip(np.sqrt((var + 1e-5) / (v + 1e-5)), 1 / 16, 16)
            w, b = ep.orig(n + ".weight"), ep.orig(n + ".bias")
            delta = ep.changes(
                {
                    n + ".weight": w * ratio,
                    n + ".bias": b + w * ratio * (mu - m) / np.sqrt(var + 1e-5),
                }
            )
            if size(edits) + size(delta) <= ep.limit:
                edits.update(delta)
        candidates.append(edits.copy())
    ep.install({})
    return [
        ("sequential BN calibration", candidates[-1]),
        ("early BN calibration", candidates[(len(candidates) - 1) // 2]),
    ]


def structural_priors(ep):
    """Direct scale and orientation priors shared across repeated blocks."""
    families = {}
    for n, k in ep.kinds.items():
        w = n + ".weight"
        if ("Norm" in k or "Scale" in k) and len(ep.shapes.get(w, ())) == 1:
            role = re.sub(r"(?<=\.)\d+(?=\.|$)", "#", n)
            families.setdefault((role, ep.shapes[w]), []).append(n)
    group, ranks = {}, []
    for names in families.values():
        for n in names:
            wname = n + ".weight"
            w = ep.orig(wname)
            if len(names) >= 3:
                peers = np.stack([ep.orig(m + ".weight") for m in names if m != n])
                center = np.median(peers, axis=0)
                disp = 1.4826 * np.median(abs(peers - center), axis=0)
                err = abs(w - center)
                scale = max(
                    float(np.median(abs(center))), float(np.median(abs(w))), 1e-6
                )
                mask = err > np.maximum(
                    5 * disp, np.maximum(0.35 * scale, 5 * np.median(err))
                )
                if mask.any():
                    new = np.where(mask, center, w)
                    updates = {wname: new}
                    bname = n + ".bias"
                    if bname in ep.shapes and all(
                        m + ".bias" in ep.shapes for m in names
                    ):
                        b = ep.orig(bname)
                        updates[bname] = np.where(
                            mask,
                            np.median(
                                [ep.orig(m + ".bias") for m in names if m != n], axis=0
                            ),
                            b,
                        )
                    piece = ep.changes(updates)
                    if piece:
                        ranks.append((float(np.mean(err[mask]) / scale), n, piece))
            # Normalizations normally preserve orientation. Use the empirical sign majority.
            med = np.median(w)
            flipped = w * med < 0
            if (
                med
                and 0 < flipped.sum() < len(w) * 0.25
                and np.quantile(abs(w), 0.2) > 0.1 * abs(med)
            ):
                changed = ep.changes({wname: np.where(flipped, -w, w)})
                group.update(changed)
    out = []
    if group and size(group) <= ep.limit:
        out.append(("align minority normalization signs", group))
    ranks.sort(key=lambda x: -x[0])
    joint = {}
    for score, n, edits in ranks:
        if size(joint) + size(edits) <= ep.limit:
            joint.update(edits)
    if joint:
        out.append(("align repeated normalization coordinates", joint))
        out.extend(("repair peer coordinates " + n, d) for _, n, d in ranks[:2])
    return out


def branch_gates(ep):
    """Silence pre-normalized residual branches through their small input gains."""
    groups = {}
    for n, k in ep.kinds.items():
        leaf = n.rsplit(".", 1)[-1].lower()
        if (
            leaf
            not in (
                "ln_1",
                "ln_2",
                "norm1",
                "norm2",
                "input_layernorm",
                "post_attention_layernorm",
                "pre_attention_layernorm",
                "pre_feedforward_layernorm",
                "final_layer_norm",
                "self_attn_layer_norm",
                "layer_norm",
            )
            or "Norm" not in k
            or n + ".weight" not in ep.shapes
        ):
            continue
        if not re.search(r"(?:^|\.)\d+(?:\.|$)", n):
            continue
        shape = ep.shapes[n + ".weight"]
        if len(shape) != 1:
            continue
        ids = np.arange(shape[0], dtype=np.int32)
        e = {}
        for key in (n + ".weight", n + ".bias"):
            if key in ep.shapes:
                mask = ep.orig(key) != 0
                if mask.any():
                    e[key] = (ids[mask], np.zeros(int(mask.sum()), dtype=np.float32))
        role = re.sub(r"(?<=\.)\d+(?=\.|$)", "#", n)
        if e:
            groups.setdefault(role, []).append((n, e))
    families = sorted(groups.values(), key=lambda g: -len(g))
    out = []
    for group in families[:4]:
        for sub in np.array_split(np.arange(len(group)), min(3, len(group))):
            edits = {k: v for i in sub for k, v in group[i][1].items()}
            out.append(
                (
                    "bypass "
                    + group[int(sub[0])][0]
                    + " through "
                    + group[int(sub[-1])][0],
                    edits,
                )
            )
    return out


def residual_groups(ep):
    """Compare a residual block with its own input and measure joint branch bypasses."""
    blocks = {}
    for name, kind in ep.kinds.items():
        if not re.search(r"(?:^|\.)(?:layers?|blocks?|h)\.\d+$", name):
            continue
        if re.search(r"Layer|Block|Residual", kind, re.I):
            blocks.setdefault((name.rsplit(".", 1)[0], kind), []).append(name)
    candidates = []
    for family in sorted(blocks.values(), key=len, reverse=True)[:2]:
        if len(family) < 2:
            continue
        activations = ep.read(ep.fit[: min(6, len(ep.fit))], family, True, True)
        energies = []
        for block in family:
            keys = [
                block + side + stat
                for side in (":in:", ":out:")
                for stat in ("mean", "var")
            ]
            if any(k not in activations for k in keys):
                continue
            m, v, m2, v2 = [activations[k].astype(float) for k in keys]
            if m.shape != m2.shape or not np.isfinite([m, v, m2, v2]).all():
                continue
            scale = np.maximum(v + v2, max(np.median(v + v2) * 0.1, 1e-8))
            distance = np.mean(
                (m - m2) ** 2 / scale
                + np.abs(np.log((np.maximum(v2, 0) + 1e-6) / (np.maximum(v, 0) + 1e-6)))
            )
            energies.append((distance, block))
        if not energies:
            continue
        order = [n for _, n in sorted(energies, reverse=True)]
        for selected in ([order[0]], order[:2], family[-max(1, len(family) // 3) :]):
            changes = {}
            for block in selected:
                gate = []
                for key, shape in ep.shapes.items():
                    if not key.startswith(block + ".") or len(shape) != 1:
                        continue
                    mod, _, field = key.rpartition(".")
                    leaf = mod.rsplit(".", 1)[-1].lower()
                    if (
                        "LayerScale" in ep.kinds.get(mod, "")
                        and field in ("lambda1", "gamma", "weight")
                    ) or (
                        leaf
                        in (
                            "ln_1",
                            "ln_2",
                            "norm1",
                            "norm2",
                            "input_layernorm",
                            "post_attention_layernorm",
                            "pre_attention_layernorm",
                            "pre_feedforward_layernorm",
                            "self_attn_layer_norm",
                            "final_layer_norm",
                            "layer_norm",
                        )
                        and field in ("weight", "bias")
                    ):
                        gate.append(key)
                if gate:
                    changes.update(
                        ep.changes(
                            {
                                name: np.zeros(ep.shapes[name], np.float32)
                                for name in gate
                            }
                        )
                    )
                else:
                    keys = [
                        k
                        for k, shape in ep.shapes.items()
                        if k.startswith(block + ".")
                        and len(shape) == 2
                        and any(
                            k.endswith(s)
                            for s in (
                                "attention.output.dense.weight",
                                "output.dense.weight",
                                "fc2.weight",
                                "down_proj.weight",
                                "wo.weight",
                                "ffn.lin2.weight",
                                "out_proj.weight",
                            )
                        )
                    ]
                    for key in keys:
                        old = ep.orig(key)
                        count = min(
                            len(old),
                            (ep.limit - size(changes))
                            // max(1, len(keys) * old.shape[1]),
                        )
                        if count <= 0:
                            continue
                        indices = np.argsort(-np.linalg.norm(old, axis=1))[:count]
                        new = old.copy()
                        new[indices] = 0
                        changes.update(ep.changes({key: new}))
            if changes and size(changes) <= ep.limit:
                candidates.append(
                    ("bypass residual blocks " + ", ".join(selected), changes)
                )
    return candidates


def classifier(ep, context, layout):
    module, names, rows, width = layout
    if any(k in context for k in names):
        return
    available = ep.limit - size(context)
    if available < 1:
        return
    ep.install(context)
    indices = np.r_[ep.fit, ep.screen]
    features, predictions = [], []
    for batch in np.array_split(indices, (len(indices) + 383) // 384):
        data = ep.read(batch, [module], True, False, True)
        if module + ":in" not in data or "outputs" not in data:
            return
        features.append(data[module + ":in"])
        predictions.append(data["outputs"])
    x, z = np.concatenate(features), np.concatenate(predictions)
    base = tuple(ep.orig(n) for n in names)
    if (
        x.ndim != 2
        or z.shape != (len(x), len(rows))
        or not np.allclose(x @ base[0][rows].T + base[1][rows], z, rtol=1e-4, atol=2e-4)
    ):
        return
    labels = ep.dev()["labels"]
    xt, xv = x[: len(ep.fit)], x[len(ep.fit) :]
    y, yv = labels[ep.fit], labels[ep.screen]
    fewshot.screen(ep, context, layout, xt, y, xv, yv, base, rows, available)
    anchors = budgeted_heads(ep.api, xt, y, names, rows, available // width)
    trans = transferred_head(xt, y, base, rows, available)
    if trans is not None:
        anchors.append(trans)
    orig = list(anchors)
    extra = classifier_alternatives(xt, y, base, rows, available)
    if ep.margin_search:
        from margin_repair import classifier_heads

        extra.extend(classifier_heads(xt, y, base, rows, available))
    anchors += extra
    # Score every feasible individual, even when a convex mixture spans different supports.
    options = []
    for a in anchors:
        if sum(np.count_nonzero(u != v) for u, v in zip(base, a)) <= available:
            options.append(a)
    for menu in (anchors, orig):
        mix = head_choices(xv, yv, base, menu, rows, ep.rng) if menu else None
        if (
            mix is not None
            and sum(np.count_nonzero(u != v) for u, v in zip(base, mix)) <= available
        ):
            options.append(mix)
    from scipy.special import logsumexp

    def rank(head):
        pred = xv @ head[0][rows].T + head[1][rows]
        return (
            (pred.argmax(1) == yv).mean(),
            float(np.mean(pred[np.arange(len(yv)), yv] - logsumexp(pred, axis=1))),
        )

    if options:
        candidate = max(options, key=rank)
        edits = ep.changes(dict(zip(names, candidate)))
        ep.assess(
            "calibrated classifier" + (" after internal repair" if context else ""),
            {**context, **edits},
        )


def run(api, seed=1, max_passes=49, extra_proposals=None):
    ep = Episode(api, seed, max_passes)
    ep.margin_search = extra_proposals is not None
    layout = None
    if ep.objective == "classification":
        try:
            layout = head_layout(ep.info)
        except ValueError:
            pass
    try:
        if min(len(ep.fit), len(ep.screen), len(ep.check)) < 2:
            raise BudgetStop
        priors = moments(ep) + symmetries(ep) + structural_priors(ep)
        if extra_proposals is not None:
            additional = extra_proposals(ep)
            ep.log("moment_proposals", count=len(additional))
            priors = additional[:6] + priors
        # Evaluate a pure interface repair before choosing any internal edit.
        if layout:
            classifier(ep, {}, layout)
        elif ep.objective == "asr":
            if "decoder_input_ids" in ep.info["dev_fields"]:
                token_repairs(ep, {})
            else:
                ctc(ep)
        elif ep.objective == "similarity":
            metric_readout(ep)
        elif ep.objective == "classification":
            dual_encoder(ep)
        elif ep.objective in (
            "denoising",
            "reconstruction",
            "audio_reconstruction",
            "segmentation",
            "depth",
        ):
            dense_repairs(ep, {})
        elif ep.objective in (
            "masked_lm",
            "lm",
            "next_token",
            "ner",
            "rtd",
            "translation",
            "ocr",
            "summarization",
        ):
            token_repairs(ep, {})
        ep.install({})
        structural = structural_candidates(
            ep.info, ep.read, np.array_split(spread(ep.fit, 64), 2), ep.orig
        )
        gates = residual_groups(ep) + branch_gates(ep)
        initial = [
            (c.label, ep.candidate(c))
            for c in [*structural[:4], *residual_bypass_candidates(ep.info)[:3]]
        ]
        norms = scale_outliers(ep.info, ep.store)
        anchored = peer_norms(ep.info, ep.orig) + embedding_anchor(ep.info, ep.orig)
        candidates = (
            priors + [(c.label, ep.candidate(c)) for c in anchored[:3]] + initial
        )
        candidates += gates[:6] + [(c.label, ep.candidate(c)) for c in norms[:7]]
        # A strongly evidenced pair may be invisible under either single edit.
        if len(priors) >= 2:
            paired = {}
            for _, parts in priors[:4]:
                if (
                    not paired.keys().isdisjoint(parts)
                    or size(paired) + size(parts) > ep.limit
                ):
                    continue
                paired.update(parts)
            if paired and len(paired) > max(len(d) for _, d in priors[:4]):
                candidates.insert(1, ("paired structural hypothesis", paired))
        limit = ep.cap - (12 if layout else 6)
        ranked = []
        for name, edits in candidates:
            if ep.passes >= limit:
                break
            value = ep.assess(name, edits)
            if value is not None:
                ranked.append((value, name, edits))
        ranked.sort(key=lambda x: x[0], reverse=True)
        combined = {}
        for value, name, edits in ranked[:5]:
            if (
                not combined.keys().isdisjoint(edits)
                or size(combined) + size(edits) > ep.limit
            ):
                continue
            combined = {**combined, **edits}
            if len(combined) > len(edits):
                score = ep.assess("joint internal repairs including " + name, combined)
                if score is not None and score[0] < value[0]:
                    break
        if layout:
            contexts = [edits for _, _, edits in ranked[:3]]
            for repairs in contexts:
                if ep.passes + 3 < ep.cap:
                    classifier(ep, repairs, layout)
        elif (
            ep.passes + 5 < ep.cap
            and ranked
            and ranked[0][0][0] > 0
            and ep.objective
            in (
                "denoising",
                "reconstruction",
                "audio_reconstruction",
                "segmentation",
                "depth",
            )
        ):
            dense_repairs(ep, ranked[0][2])
    except BudgetStop:
        pass
    accepted = False
    try:
        if (
            getattr(ep, "shot_quality", 0) > max(ep.best[0], 0)
            and ep.passes + (len(ep.check) + 383) // 384 <= ep.cap
        ):
            accepted = fewshot.confirm(ep)
        elif ep.leader:
            ep.install(ep.leader)
            s, _ = ep.call(dict(type="evaluate", model="both"), ep.check, reserve=0)
            paired = s["paired"]
            accepted = (
                paired["difference_edited_minus_original"]
                > 2 * paired["standard_error"]
            )
            ep.log("locked_confirmation", proposal=ep.name, accepted=accepted, **paired)
    except BudgetStop:
        pass
    finally:
        if not accepted:
            ep.install({})
    usage = api.usage()
    outcome = dict(
        accepted=accepted,
        forwards=usage["forward_passes_used"],
        edited_params=usage["edited_params"],
    )
    ep.log("finish", **outcome)
    return outcome

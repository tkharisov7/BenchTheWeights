"""Offline CPU replay of paired repairs on synthetic MLPs.

Run from the repository root with PYTHONPATH=src python looped-wsp/pilot.py.
"""
from itertools import combinations
from math import log

import torch
from torch import nn

from benchtheweights.models import MnistMLP

PAIRS = torch.tensor(list(combinations(range(9), 2)))
MASK = torch.eye(9, dtype=torch.bool)
ACTIONS = torch.cat([torch.zeros(1, 9, dtype=torch.bool), MASK, MASK[PAIRS].any(1)])
FIT, CHECK, HIDDEN = 64, 128, 512


def queries(hidden, params, actions, swap):
    # Four groups in the middle layer, five in the last. Each action affects six columns.
    # Environment only. Precompute separate candidate evaluations from a common unaffected layer.
    def apply(layer, columns, offset, count):
        w, b = params[layer + '.weight'], params[layer + '.bias']
        changed = w.clone()
        groups = w[:, :, :count * 6].unflatten(-1, (count, 6))
        changed[:, :, :count * 6] = (groups.flip(-1) if swap else -groups).flatten(-2)
        selected = actions[..., offset : offset + count].repeat_interleave(6, -1)
        active = nn.functional.pad(selected, (0, 32 - 6 * count))
        edited = torch.where(active[:, :, None], changed[:, None], w[:, None])
        return columns @ edited.transpose(-1, -2) + b[:, None, None]

    mid = apply('mid_layer', hidden[:, None], 0, 4).relu()
    return apply('output_layer', mid, 4, 5)


def features(z, y):
    # Only the original and nine single-edit outputs, with development labels.
    base, single = z[:, :1], z[:, 1:10]
    i, j = PAIRS.T
    estimate = single[:, i] + single[:, j] - base

    def stats(v):
        correct = v.argmax(-1) == y[:, None]
        target = v.gather(-1, y[:, None, :, None].expand(-1, v.size(1), -1, 1)).squeeze(-1)
        gap = target - v.amax(-1)
        return torch.stack([correct.float().mean(-1), gap.mean(-1), gap.std(-1),
                            (target - v.mean(-1)).mean(-1), (v - base).square().mean((-1, -2)).sqrt()], -1)

    a, b = stats(base), stats(single)
    c = stats(estimate)
    cross = ((i < 4) != (j < 4)).float()[None, :, None].expand(len(z), -1, -1)
    x = torch.cat([a.expand_as(c), b[:, i] + b[:, j], (b[:, i] - b[:, j]).abs(), c, cross], -1)
    return x, c[:, :, 0]


@torch.no_grad()
def generate(seed, n, swap=False, test=False):
    assert n % 32 == 0
    torch.manual_seed(seed)
    rows = []
    for _ in range(n // 32):
        models = [MnistMLP(32) for _ in range(32)]
        p = {k: torch.stack([m.state_dict()[k] for m in models]) for k in models[0].state_dict()}
        n_inputs = FIT + (CHECK + HIDDEN if test else 0)
        x = (torch.randint(256, (32, n_inputs, 784)) / 255.0 - 0.1307) / 0.3081
        h = (x @ p['input_layer.weight'].transpose(1, 2) + p['input_layer.bias'][:, None]).relu()
        clean = queries(h, p, ACTIONS[:1].expand(32, -1, -1), swap)[:, 0]
        torch.testing.assert_close(clean[0], models[0](x[0]))
        labels = clean.argmax(-1)
        truth = torch.randint(36, (32,))
        fault = ACTIONS[truth + 10, None]
        # Group flips and reversals are disjoint involutions. Applying a repair toggles the fault.
        z = queries(h[:, :FIT], p, fault ^ ACTIONS[:46 if test else 10], swap)
        feat, rank = features(z[:, :10], labels[:, :FIT])
        row = [feat, truth, rank]
        if test:
            assert torch.equal(z[torch.arange(32), truth + 10], clean[:, :FIT])
            # Check a damaged target against the repository network itself.
            for action in PAIRS[truth[0]].tolist():
                layer = models[0].mid_layer if action < 4 else models[0].output_layer
                start = 6 * (action if action < 4 else action - 4)
                group = layer.weight[:, start : start + 6]
                group.copy_(group.flip(-1) if swap else -group)
            torch.testing.assert_close(z[0, 0], models[0](x[0, :FIT]))
            acc = (z.argmax(-1) == labels[:, None, :FIT]).float().mean(-1)
            # Cache counterfactuals for offline comparison. Each policy only checks its single finalist.
            rest = queries(h[:, FIT:], p, fault ^ ACTIONS, swap)
            hit = (rest.argmax(-1) == labels[:, None, FIT:]).float()
            check, hidden = hit.split([CHECK, HIDDEN], dim=2)
            delta = check - check[:, :1]
            accepted = delta.mean(2) > 2 * delta.std(2) / CHECK**0.5
            after = torch.where(accepted, hidden.mean(2), hidden[:, :1].mean(2))
            row.extend([acc, after])
        rows.append(row)
    return [torch.cat(t) for t in zip(*rows)]


class Ranker(nn.Module):
    def __init__(self, loops):
        super().__init__()
        self.loops = loops
        if loops == 'mlp':
            self.net = nn.Sequential(nn.Linear(21, 64), nn.ReLU(), nn.Linear(64, 18), nn.ReLU(), nn.Linear(18, 1))
        else:
            self.embed = nn.Linear(21, 16)
            self.block = nn.TransformerEncoderLayer(16, 2, 32, dropout=0.0, batch_first=True)
            self.out = nn.Linear(16, 1)

    def forward(self, x):
        if self.loops == 'mlp':
            return self.net(x).squeeze(-1)
        u = h = self.embed(x)
        for k in range(4 if self.loops == 'anchor' else self.loops):
            h = self.block(h)
            if self.loops == 'anchor':
                beta = 1 / log(k + 3)
                h = beta * u + (1 - beta) * h
        return self.out(h).squeeze(-1)


def train(x, y, seed, loops):
    torch.manual_seed(seed)
    model = Ranker(loops)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    for _ in range(5):
        for idx in torch.randperm(len(x)).split(64):
            loss = nn.functional.cross_entropy(model(x[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval().requires_grad_(False)


def main():
    torch.set_num_threads(1)
    assert 2 * 6 * 32 <= 0.03 * sum(p.numel() for p in MnistMLP(32).parameters())
    assert ACTIONS.shape == (46, 9)  # Unchanged, nine singles and 36 pairs.

    X, Y, _ = generate(130, 4096)
    mean, std = X.mean((0, 1)), X.std((0, 1)).clamp_min(1e-5)
    trained = {}
    for depth in ['mlp', 1, 4, 'anchor']:
        for seed in [11, 22, 33]:
            ranker = train((X - mean) / std, Y, seed, depth)
            trained[f'K={depth} seed={seed}'] = ranker
            print('trained', depth, seed, sum(p.numel() for p in ranker.parameters()))
    for swap in (False, True):
        x, y, add, acc, verified = generate(991, 512, swap, test=True)
        valid = verified[:, 0] < 1
        print('reverse groups' if swap else 'sign flips', 'positive gaps', valid.sum().item(),
              'of', len(y), 'median initial accuracy', verified[:, 0].median().item())
        individual = acc[torch.arange(len(y))[:, None], PAIRS[y] + 1]
        flat = valid & (individual <= acc[:, :1]).all(1) & (acc[:, 0] < 1)
        print('cases where neither correct single improved screen but pair did', flat.sum().item())

        def solves(candidates):
            # Fixed tie break by index in every arm. Check only the highest scoring candidate.
            assert candidates.size(1) + 1 <= 49  # Reserve the final paired confirmation.
            ids = candidates.sort(1).values
            winner = ids.gather(1, acc.gather(1, ids).argmax(1, keepdim=True))
            repaired = verified.gather(1, winner).flatten()
            return (repaired - verified[:, 0]) >= 0.75 * (1 - verified[:, 0])

        # Exhaust each eight-action subset BEFORE conditioning on the identity of the faults.
        leave_one_out = []
        for omitted in range(9):
            ids = torch.where(~ACTIONS[:, omitted])[0]
            assert len(ids) + 1 == 38
            leave_one_out.append(solves(ids.expand(len(y), -1)))
        outcomes = torch.stack(leave_one_out, dim=1)[valid].float()
        required = ACTIONS[y + 10][valid]
        print('38 requests, omitted irrelevant vs required action, solve %',
              round(100 * float(outcomes[~required].mean()), 2), round(100 * float(outcomes[required].mean()), 2))

        per_policy = {}
        print('name / max simulated target requests / exact pair in shortlist % / >=75% recovery % / solves on flat subset')

        def report(name, choices):
            combined = torch.cat([torch.arange(10).expand(len(y), -1), choices + 10], 1)
            solved = solves(combined)
            recall = (y[:, None] == choices).any(1)
            per_policy.setdefault(name.split(' seed')[0], []).append(solved[valid].float())
            print(f'{name:24s}', 11 + choices.size(1), round(100 * recall[valid].float().mean().item(), 1),
                  round(100 * solved[valid].float().mean().item(), 1), int(solved[flat].sum()))

        report('all pairs', torch.arange(36).expand(len(y), -1))
        report('sum of single accuracies', acc[:, 1:10][:, PAIRS].sum(2).topk(4).indices)
        report('additive logits', add.topk(4).indices)
        for name, model in trained.items():
            report(name, model((x - mean) / std).topk(4).indices)

        # Pair by episode, averaging optimizer seeds first. Intervals condition on the fitted rankers.
        scores = {name: torch.stack(rows).mean(0) * 100 for name, rows in per_policy.items()}
        print('mean solve rate %', {name: round(float(row.mean()), 2) for name, row in scores.items()})
        torch.manual_seed(2727)
        indices = torch.randint(int(valid.sum()), (4000, int(valid.sum())))
        for other in ['K=mlp', 'K=1', 'K=anchor', 'additive logits']:
            diff = scores['K=4'] - scores[other]
            lo, hi = diff[indices].mean(1).quantile(torch.tensor([0.025, 0.975]))
            print(f'K=4 minus {other} in pp, paired 95% bootstrap over episodes: {diff.mean():.2f} [{lo:.2f}, {hi:.2f}]')


if __name__ == '__main__':
    main()

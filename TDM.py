import os
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[name] = '4'
import argparse
import copy
import hashlib
import json
from pathlib import Path
import random
import numpy as np
import torch
from torch.nn import functional as F
from model import Tenc
from diffusion import diffusion

ROOT = Path(__file__).resolve().parent


def edited_context(model, states, lengths, setting):
    batch, width = states.shape
    positions = torch.arange(width, device=states.device)[None, :].expand(batch, -1)
    valid = states.ne(model.item_num) & (positions < lengths[:, None])
    with torch.no_grad():
        embeddings = model.cacu_x(states)
        pairs = valid[:, :-1] & valid[:, 1:]
        cosine = F.cosine_similarity(embeddings[:, :-1], embeddings[:, 1:], dim=2)
        continuity = F.softmax(cosine.masked_fill(~pairs, -1e9), 1) * pairs
        entropy = -(continuity * (continuity + 1e-9).log()).sum(1)
        stability = F.softmax(entropy if setting['entropy'] == 'positive' else -entropy, 0)
        edit = torch.rand(batch, device=states.device) < (setting['p1'] * stability * batch).clamp(0, 1)
        probability = torch.cat((continuity * setting['p2'] * width,
                                 torch.zeros(batch, 1, device=states.device)), 1).clamp(0, 1)
        removable = valid & (positions < (valid.sum(1) - 1)[:, None])
        keep = valid & ~(edit[:, None] & removable & (torch.rand_like(probability) < probability))
        order = (positions + (~keep) * width).argsort(dim=1, stable=True)
        compact = states.gather(1, order)
        count = keep.sum(1)
        compact = compact.masked_fill(positions >= count[:, None], model.item_num)
        lengths = count.clamp_min(1)
    inputs = model.item_embeddings(compact)
    inputs = inputs + model.positional_embeddings(torch.arange(width, device=states.device))
    mask = compact.ne(model.item_num).to(inputs.dtype).unsqueeze(-1)
    sequence = model.emb_dropout(inputs) * mask
    attention = model.mh_attn(model.ln_1(sequence), sequence)
    feed_forward = model.feed_forward(model.ln_2(attention)) * mask
    feed_forward = model.ln_3(feed_forward)
    context = feed_forward[torch.arange(batch, device=states.device), lengths - 1]
    keep_context = (torch.rand(batch, 1, device=states.device) >= setting['p']).to(context.dtype)
    return context * keep_context + model.none_embedding(
        torch.zeros(batch, dtype=torch.long, device=states.device)) * (1 - keep_context)


def training_loss(model, diff, clean, context, times, targets, setting):
    prediction = model(diff.q_sample(clean, times), context, times)
    loss = F.mse_loss(prediction, clean)
    if setting['aux_ce']:
        classes = F.normalize(model.item_embeddings.weight[:model.item_num], dim=-1)
        logits = F.normalize(prediction, dim=-1) @ classes.T / setting['ce_temperature']
        loss = loss + setting['aux_ce'] * F.cross_entropy(logits, targets)
    return loss


def evaluate(model, diff, data, seed, batch_size):
    model.eval()
    ranks = []
    device = model.device
    with torch.random.fork_rng(devices=[0] if device.type == 'cuda' else []), torch.inference_mode():
        torch.manual_seed(seed)
        for begin in range(0, len(data['target']), batch_size):
            sequences = torch.as_tensor(data['seq'][begin:begin + batch_size], device=device)
            lengths = torch.as_tensor(data['len_seq'][begin:begin + batch_size], device=device)
            scores = model.predict(sequences, lengths, diff)[:, :model.item_num]
            assert bool(torch.isfinite(scores).all())
            top = scores.topk(min(50, model.item_num), dim=1).indices
            targets = torch.as_tensor(data['target'][begin:begin + batch_size], device=device)
            matches = top.eq(targets[:, None])
            rank = torch.where(matches.any(1), matches.long().argmax(1) + 1, 0)
            ranks.append(rank.cpu().numpy())
    ranks = np.concatenate(ranks)
    metrics = {}
    for k in (10, 20, 50):
        hit = (ranks > 0) & (ranks <= k)
        gains = np.zeros(len(ranks))
        gains[hit] = 1 / np.log2(ranks[hit] + 1)
        metrics[f'HR@{k}'] = float(hit.mean())
        metrics[f'NDCG@{k}'] = float(gains.mean())
    return metrics


def load_data(dataset, split, metadata):
    path = ROOT / 'data' / dataset / f'{split}.npz'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == metadata['splits'][split]['sha256']
    with np.load(path, allow_pickle=False) as archive:
        data = {name: archive[name] for name in archive.files}
    assert len(data['target']) == metadata['splits'][split]['rows']
    return data


def run(dataset, seed, setting, device, smoke=False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    metadata = json.loads((ROOT / 'data' / dataset / 'metadata.json').read_text())
    train = load_data(dataset, 'train', metadata)
    validation = load_data(dataset, 'val', metadata)
    if smoke:
        train = {k: v[:5] for k, v in train.items()}
        validation = {k: v[:5] for k, v in validation.items()}
    model = Tenc(setting['hidden_factor'], metadata['item_num'], metadata['seq_size'],
                 setting['dropout_rate'], 'mlp1', device).to(device)
    diff = diffusion(setting['timesteps'], .0001, .02, setting['w'], 100,
                     eta=0., sampling_steps=setting['sampling_steps'], beta_sche=setting['beta_sche'])
    optimizer = torch.optim.AdamW(model.parameters(), lr=setting['lr'], weight_decay=setting['weight_decay'])
    best, stale, selected, best_state, best_validation = -1., 0, None, None, None
    maximum = 1 if smoke else setting['epoch']
    batch_size = 2 if smoke else setting['batch_size']
    for epoch in range(maximum):
        model.train()
        order = np.random.permutation(len(train['target']))
        seen = 0
        for begin in range(0, len(order), batch_size):
            indices = order[begin:begin + batch_size]
            sequences, lengths, targets = [torch.as_tensor(train[k][indices], device=device)
                                           for k in ('seq', 'len_seq', 'target')]
            optimizer.zero_grad(set_to_none=True)
            clean = model.cacu_x(targets)
            context = edited_context(model, sequences, lengths, setting)
            times = torch.randint(setting['timesteps'], (len(indices),), device=device)
            loss = training_loss(model, diff, clean, context, times, targets, setting)
            assert bool(torch.isfinite(loss))
            loss.backward()
            if setting['gradient_clip']:
                torch.nn.utils.clip_grad_norm_(model.parameters(), setting['gradient_clip'])
            optimizer.step()
            seen += len(indices)
        assert seen == len(train['target'])
        if (epoch + 1) % setting['eval'] == 0 or epoch + 1 == maximum:
            value = evaluate(model, diff, validation, seed + 10000, setting['eval_batch_size'])
            if value['NDCG@20'] > best:
                best, stale, selected = value['NDCG@20'], 0, epoch
                best_state = copy.deepcopy(model.state_dict())
                best_validation = value
            else:
                stale += 1
        if stale >= setting['patience']:
            break
    model.load_state_dict(best_state)
    model.eval().requires_grad_(False)
    result = {'dataset': dataset, 'seed': seed, 'selected_epoch': selected, 'validation': best_validation}
    if not smoke:
        test = load_data(dataset, 'test', metadata)
        result['test'] = evaluate(model, diff, test, seed + 20000, setting['eval_batch_size'])
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True, choices=['yc', 'ks', 'zhihu'])
    parser.add_argument('--cuda', type=int, default=0)
    parser.add_argument('--random_seed', type=int)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.cuda)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    setting = json.loads((ROOT / 'settings.json').read_text())[args.data]
    seeds = setting['seeds'] if args.random_seed is None else [args.random_seed]
    for seed in seeds:
        print(json.dumps(run(args.data, seed, setting, device, args.smoke), allow_nan=False), flush=True)


if __name__ == '__main__':
    main()

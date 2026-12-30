"""Check the squeezing bar on Pythia-410M: after y- is pushed down once, do exactly
the tokens with pi_j > sum(pi^2) - pi(y-) rise, and the others fall?"""
import json, os, random, sys
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODELS = sys.argv[1].split(',')
N = int(sys.argv[2])
STEP = float(sys.argv[3])      # length of the SGD step; 0.01 is about one RMSprop step at lr 5e-7

device = 'cuda' if torch.cuda.is_available() else 'cpu'
name = 'EleutherAI/pythia-410m-deduped'
tok = AutoTokenizer.from_pretrained(name)
rows = [json.loads(l) for l in open('data/helpful-base/train_dpo.jsonl', encoding='utf-8')]
rows = [r for r in rows if len(r['prompt']) + max(len(r['chosen']), len(r['rejected'])) < 1200
        and r['chosen'] != r['rejected']]
random.Random(0).shuffle(rows)
rows = rows[:N]


def encode(prompt, answer):
    p = tok(prompt)['input_ids']
    a = tok(answer)['input_ids'] + [tok.eos_token_id]
    return torch.tensor([p + a], device=device), len(p), torch.tensor(a, device=device)


def answer_logps(model, x):
    ids, n, _ = x
    return model(ids).logits[0, n - 1:-1].float().log_softmax(-1)


BINS = [(0, 1e-3), (1e-3, 1e-1), (1e-1, 1.01)]
all_results = {}
for run in MODELS:
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32).to(device).eval()
    if run != 'base':
        state = torch.load(f'exp_results/{run}/policy.pt', map_location='cpu')['state']
        model.load_state_dict(state)
        del state
    params = [p for p in model.parameters()]
    saved = [p.detach().clone() for p in params]

    # one token: push down a single y- token (the paper's setting)
    # whole y-:  push down every token of y-
    # DPO pair:  a full DPO step, y+ up and y- down
    for kind in ['one token', 'whole y-', 'DPO pair']:
        stat = [[0] * 8 for _ in BINS]
        for r in rows:
            xc, xr = encode(r['prompt'], r['chosen']), encode(r['prompt'], r['rejected'])
            y = xr[2]
            pos = torch.arange(len(y), device=device)
            if kind == 'one token':
                pos = pos[random.Random(len(r['prompt'])).randrange(len(y))][None]

            logp = answer_logps(model, xr)
            loss = logp[pos, y[pos]].sum()
            if kind == 'DPO pair':
                loss = loss - answer_logps(model, xc)[torch.arange(len(xc[2]), device=device), xc[2]].sum()
            grads = torch.autograd.grad(loss, params)
            norm = torch.sqrt(sum((g ** 2).sum() for g in grads))

            with torch.no_grad():
                before = logp.detach()[pos]
                for p, g in zip(params, grads):
                    p -= STEP / norm * g
                after = answer_logps(model, xr)[pos]
                for p, s in zip(params, saved):
                    p.copy_(s)

                pi, yp = before.exp(), y[pos][:, None]
                pi_y = pi.gather(1, yp)
                bar = (pi ** 2).sum(-1, keepdim=True) - pi_y
                predicted, actual = pi > bar, after > before
                other = torch.ones_like(predicted).scatter_(1, yp, False)   # y- itself is not counted
                best = pi.argmax(-1, keepdim=True)
                best_ok = (best != yp)[:, 0]
                best_up = actual.gather(1, best)[:, 0]
                best_gain = (after.gather(1, best).exp() - pi.gather(1, best))[:, 0]
                for b, (lo, hi) in enumerate(BINS):
                    m = (pi_y[:, 0] >= lo) & (pi_y[:, 0] < hi)
                    if not m.any():
                        continue
                    P, A, O = predicted[m], actual[m], other[m]
                    s = stat[b]
                    s[0] += m.sum().item()                      # positions
                    s[1] += (P & O).sum().item()                # tokens above the bar
                    s[2] += (P & A & O).sum().item()            # ... that rose
                    s[3] += (~P & O).sum().item()               # tokens below the bar
                    s[4] += (~P & ~A & O).sum().item()          # ... that fell
                    s[5] += (m & best_ok).sum().item()          # positions where argmax is not y-
                    s[6] += (m & best_ok & best_up).sum().item()
                    s[7] += best_gain[m & best_ok].sum().item()

        def pct(a, b):
            return f'{a / b:6.1%}' if b else '   -  '
        print(f'\n{run} | {kind}')
        print('  pi(y-)        positions  above bar: rose  below bar: fell  all correct  argmax rose  argmax change')
        total = [sum(c) for c in zip(*stat)]
        for label, s in zip(['< 0.001', '0.001 - 0.1', '> 0.1', 'all'], stat + [total]):
            if s[0]:
                print(f'  {label:12} {s[0]:10d}  {pct(s[2], s[1]):>15}  {pct(s[4], s[3]):>15}  '
                      f'{pct(s[2] + s[4], s[1] + s[3]):>11}  {pct(s[6], s[5]):>11}  {s[7] / max(s[5], 1):+13.4f}'
                      f'   ({s[1] / s[0]:.0f} tokens above per position)')
        all_results[f'{run} | {kind}'] = stat
    del model, params, saved
    torch.cuda.empty_cache()
json.dump(all_results, open(f'squeezing_bar_step{STEP}.json', 'w'))
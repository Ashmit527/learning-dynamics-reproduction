"""Check Proposition 1 on Pythia-70M: does -lr * A * K * G predict one real SGD step?"""
import json, math
import torch
from torch.func import functional_call, jvp
from transformers import AutoTokenizer, AutoModelForCausalLM

# the library computes the attention softmax in float32; keep it in float64 here
_softmax = torch.nn.functional.softmax
torch.nn.functional.softmax = lambda x, dim=None, dtype=None: _softmax(x, dim=dim, dtype=x.dtype)

device = 'cuda' if torch.cuda.is_available() else 'cpu'
name = 'EleutherAI/pythia-70m'
tok = AutoTokenizer.from_pretrained(name)
# float64, so that rounding does not hide the small O(lr^2) error
model = AutoModelForCausalLM.from_pretrained(name, attn_implementation='eager').double().to(device).eval()
params = {k: p.detach().clone() for k, p in model.named_parameters()}

rows = [json.loads(l) for l in open('data/helpful-base/train_dpo.jsonl', encoding='utf-8')]
rows = [r for r in rows if len(r['prompt']) < 200 and 10 < len(r['chosen']) < 200 and 10 < len(r['rejected']) < 200]


def encode(prompt, answer):
    p = tok(prompt)['input_ids']
    a = tok(answer)['input_ids'] + [tok.eos_token_id]
    return torch.tensor([p + a], device=device), len(p), torch.tensor(a, device=device)


def answer_logits(ps, x):
    ids, n, _ = x
    return functional_call(model, ps, (ids,), {'use_cache': False}).logits[0, n - 1:-1]


def log_pi(z, y):
    return z.log_softmax(-1)[torch.arange(len(y), device=device), y].sum()


def check(xu, xo, lrs):
    # G: gradient of the SFT loss with respect to the logits of x_u (pi - e_y)
    ps = {k: p.clone().requires_grad_() for k, p in params.items()}
    zu = answer_logits(ps, xu)
    G = zu.detach().softmax(-1)
    G[torch.arange(len(xu[2]), device=device), xu[2]] -= 1
    grad = dict(zip(ps, torch.autograd.grad(zu, list(ps.values()), grad_outputs=G)))  # J_u^T G

    # K G = J_o (J_u^T G), computed without building the V x V matrix K
    zo, KG = jvp(lambda q: answer_logits(q, xo), (params,), (grad,))

    # A = I - 1 pi^T, applied to the logit change, then read at the tokens of y_o
    AKG = KG - (zo.softmax(-1) * KG).sum(-1, keepdim=True)
    slope = -AKG[torch.arange(len(xo[2]), device=device), xo[2]].sum().item()

    before = log_pi(zo, xo[2]).item()
    out = []
    for lr in lrs:
        with torch.no_grad():
            new = {k: params[k] - lr * grad[k] for k in params}
            actual = log_pi(answer_logits(new, xo), xo[2]).item() - before
        out.append((lr, lr * slope, actual, abs(actual - lr * slope)))
    return out


lrs = [10 ** (-e / 2) for e in range(20, 11, -1)]      # 1e-10 ... 1e-6
results = {'same example': [], 'same question, other answer': [], 'other question': []}
for i in range(8):
    r, s = rows[i], rows[i + 100]
    xu = encode(r['prompt'], r['chosen'])
    results['same example'].append(check(xu, xu, lrs))
    results['same question, other answer'].append(check(xu, encode(r['prompt'], r['rejected']), lrs))
    results['other question'].append(check(xu, encode(s['prompt'], s['chosen']), lrs))

for kind, runs in results.items():
    print('\n' + kind)
    print('      lr   predicted      actual   relative error')
    for j, lr in enumerate(lrs):
        p, a, e = (sum(abs(r[j][c]) for r in runs) / len(runs) for c in (1, 2, 3))
        print(f'{lr:8.1e} {p:11.3e} {a:11.3e} {e / a:12.2%}')
    # error ~ lr^2 means a slope of 2 on a log-log plot (fit on the 5 smallest learning rates)
    slopes = [math.log(r[4][3] / r[0][3]) / math.log(lrs[4] / lrs[0]) for r in runs]
    print('error grows as lr ^', ', '.join(f'{s:.2f}' for s in slopes))
json.dump({'lrs': lrs, 'results': results}, open('one_step_results.json', 'w'))
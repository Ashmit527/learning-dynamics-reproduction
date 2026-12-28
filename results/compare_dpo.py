import json
import matplotlib.pyplot as plt

runs = {
    'dpo_beta005': 'beta 0.05',
    'dpo_410m_ep4': 'beta 0.1 (paper)',
    'dpo_beta05': 'beta 0.5',
    'dpo_from_sft8': 'beta 0.1, after 8-epoch SFT',
}
panels = {
    'chosen': 'logps_eval_prob_train/chosen',
    'rejected': 'logps_eval_prob_train/rejected',
    'argmax': 'argmax_prob_logits',
}

fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
for folder, label in runs.items():
    rows = [json.loads(line) for line in open(f'{folder}/prob_train_metrics.json')]
    x = [i * 1000 for i in range(len(rows))]
    print(label)
    for ax, (name, key) in zip(axes, panels.items()):
        y = [r[key] for r in rows]
        ax.plot(x, [v - y[0] for v in y], marker='o', markersize=3, label=label)
        print(f'   {name:9s} start {y[0]:7.1f}  end {y[-1]:7.1f}  change {y[-1] - y[0]:+7.1f}')

for ax, name in zip(axes, panels):
    ax.axhline(0, color='gray', linewidth=0.8)
    ax.set_title(name)
    ax.set_xlabel('training examples seen')
axes[0].set_ylabel('change in log-probability')
axes[0].legend(fontsize=8)
plt.tight_layout()
plt.savefig('compare_dpo.png', dpi=150)
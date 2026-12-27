import json
import matplotlib.pyplot as plt

rows = [json.loads(line) for line in open('prob_train_metrics.json')]
print('evaluations:', len(rows))

x = [i * 1000 for i in range(len(rows))]
names = ['chosen', 'chosen_gptsemantic', 'rejected', 'reject_gptsemantic',
         'irr_train', 'irr_test', 'random_permute']
keys = {name: 'logps_eval_prob_train/' + name for name in names}
keys['argmax'] = 'argmax_prob_logits'

for name, key in keys.items():
    y = [r[key] for r in rows]
    change = [v - y[0] for v in y]
    plt.plot(x, change, marker='o', markersize=4, label=name)
    print(f'{name:20s} start {y[0]:8.1f}  end {y[-1]:8.1f}  change {change[-1]:+7.1f}')

plt.axhline(0, color='gray', linewidth=0.8)
plt.xlabel('training examples seen')
plt.ylabel('change in log-probability')
plt.title('DPO after SFT, Pythia-410M, HH, beta 0.1')
plt.ylim(-130, 25)
plt.legend(loc='lower left', ncol=2, fontsize=8)
plt.savefig('dpo_curves.png', dpi=150)
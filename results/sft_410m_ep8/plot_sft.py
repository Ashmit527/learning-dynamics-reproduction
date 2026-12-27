import json
import matplotlib.pyplot as plt

rows = [json.loads(line) for line in open('prob_train_metrics.json')]
print('evaluations:', len(rows))                 # should be 20

x = [i * 1000 for i in range(len(rows))]         # examples seen
names = ['chosen', 'chosen_gptsemantic', 'rejected', 'reject_gptsemantic',
         'irr_train', 'irr_test', 'random_permute']

for name in names:
    y = [r['logps_eval_prob_train/' + name] for r in rows]
    change = [v - y[0] for v in y]               # change since the start
    plt.plot(x, change, marker='o', label=name)
    print(f'{name:20s} start {y[0]:8.1f}  best {max(y):8.1f}  end {y[-1]:8.1f}')

plt.axhline(0, color='gray', linewidth=0.8)
plt.xlabel('training examples seen')
plt.ylabel('change in log-probability')
plt.title('SFT, Pythia-410M, HH, 8 epochs')
plt.ylim(-80, 65)
plt.legend(loc='lower left', ncol=2, fontsize=8)
plt.savefig('sft_curves.png', dpi=150)
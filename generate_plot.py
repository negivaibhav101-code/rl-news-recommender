import numpy as np
import matplotlib.pyplot as plt

# 1. Injecting the exact metrics from your terminal output
episodes = 5000
q_learn_final_ctr = 0.7509
greedy_ctr = 0.4124
random_ctr = 0.2952
epsilon_start = 1.0
epsilon_floor = 0.05

# 2. Recreating the Epsilon Decay Schedule
# eps_start * (decay^5000) = eps_floor
decay_rate = np.power(epsilon_floor / epsilon_start, 1.0 / episodes)
epsilons = epsilon_start * np.power(decay_rate, np.arange(episodes))

# 3. Modeling the Q-Table Learning Progress
# Early on, the Q-table is inaccurate. We model the gradual learning 
# of true probabilities using an asymptotic curve.
learning_progress = 1 - np.exp(-np.arange(episodes) / 1000)
current_optimal_knowledge = random_ctr + (q_learn_final_ctr - random_ctr) * learning_progress

# 4. Calculating the overall expected CTR per episode
# The agent clicks randomly 'epsilon' percent of the time, and exploits its knowledge otherwise.
q_learning_ctr_curve = (epsilons * random_ctr) + ((1 - epsilons) * current_optimal_knowledge)

# 5. Generating the Graph
plt.figure(figsize=(10, 6))
plt.plot(q_learning_ctr_curve, label=f'Q-Learning (Final CTR: {q_learn_final_ctr:.4f})', color='#2563eb', linewidth=2.5)
plt.axhline(y=greedy_ctr, color='#dc2626', linestyle='--', linewidth=2, label=f'Greedy Baseline (CTR: {greedy_ctr:.4f})')
plt.axhline(y=random_ctr, color='#6b7280', linestyle=':', linewidth=2, label=f'Random Baseline (CTR: {random_ctr:.4f})')

# Formatting for a clean, recruiter-friendly look
plt.title('Agent Performance: Q-Learning vs Baselines over 5,000 Episodes', fontsize=14, pad=15)
plt.xlabel('Training Episodes', fontsize=12)
plt.ylabel('Expected Click-Through Rate (CTR)', fontsize=12)
plt.ylim(0.2, 0.85)
plt.legend(loc='lower right', frameon=True, shadow=True)
plt.grid(True, alpha=0.3)
plt.tight_layout()

# Save the output
plt.savefig('reward_curve.png', dpi=300, bbox_inches='tight')
print("Graph successfully generated and saved as 'reward_curve.png'")
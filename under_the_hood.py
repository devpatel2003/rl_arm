"""SAC (Soft Actor-Critic) — key algorithm snippets for presentation.

These illustrate what Stable Baselines3 implements internally when you call
SAC(...) in sac_agent.py. Not executed directly; shown for explanation only.
"""

import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Normal


# ── 1. Stochastic Actor (reparameterization trick) ────────────────────────────
# The policy outputs a distribution, not a single action.
# rsample() draws a sample while keeping the gradient flowing back through it.

def get_action(self, state):
    mean, log_std = self.forward(state)
    std = log_std.exp()
    normal = Normal(mean, std)
    x_t = normal.rsample()           # reparameterization: μ + ε·σ
    action = torch.tanh(x_t)         # squash to [-1, 1]
    log_prob = normal.log_prob(x_t) - torch.log(1 - action.pow(2) + 1e-6)
    return action, log_prob.sum(1, keepdim=True)


# ── 2. Entropy-augmented Bellman target (critic update) ───────────────────────
# Twin critics (q1, q2) reduce overestimation bias.
# The entropy term α·H discourages the policy from collapsing to a single action.

def update_critic(states, actions, rewards, next_states, dones,
                  actor, critic, critic_target, alpha, gamma):
    with torch.no_grad():
        next_action, next_log_pi = actor.get_action(next_states)
        q1_next, q2_next = critic_target(next_states, next_action)
        min_q_next = torch.min(q1_next, q2_next) - alpha * next_log_pi  # ← entropy term
        target_q = rewards + (1 - dones) * gamma * min_q_next

    q1, q2 = critic(states, actions)
    critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
    return critic_loss


# ── 3. Actor update (maximise Q + entropy) ────────────────────────────────────
# Instead of just maximising Q, the actor also maximises entropy H(π).
# This keeps the policy exploratory and prevents premature commitment.

def update_actor(states, actor, critic, alpha):
    actions, log_pi = actor.get_action(states)
    q1, q2 = critic(states, actions)
    min_q = torch.min(q1, q2)
    actor_loss = (alpha * log_pi - min_q).mean()   # entropy regularises greed
    return actor_loss


# ── 4. Automatic entropy tuning ───────────────────────────────────────────────
# α rises when the policy is too deterministic (low entropy).
# α falls when the policy is too random (high entropy).
# Target entropy heuristic: −|action_dim| (e.g. −6 for our 6-dim action space).

def update_alpha(log_alpha, log_pi, target_entropy):
    alpha_loss = -(log_alpha * (log_pi + target_entropy).detach()).mean()
    return alpha_loss

target_entropy = -6   # = -action_dim for our environment


# ── 5. Replay buffer sample (off-policy) ──────────────────────────────────────
# SAC is off-policy: it learns from transitions collected by any past version
# of the policy, not just the current one. This dramatically improves sample
# efficiency compared to on-policy methods like PPO.

def sample(buffer, batch_size):
    idx = np.random.randint(0, len(buffer), size=batch_size)
    states, actions, rewards, next_states, dones = zip(*[buffer[i] for i in idx])
    return map(torch.FloatTensor, [states, actions, rewards, next_states, dones])

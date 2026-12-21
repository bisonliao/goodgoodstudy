"""CartPole-v1 上对比 REINFORCE 和带 V(s) 基线的 VPG。

    python clean/vpg.py
    python clean/vpg.py --algo vpg --seed 1
    for seed in 0 1 2 3 4; do python clean/vpg.py --seed "$seed"; done
    tensorboard --logdir runs/cartpole

每批采集完整回合后更新一次策略。用训练时最近 100 回合的平均回报
首次达到 475 分所需的环境步数比较样本效率，越小越好。
train/return_100 按环境步数绘制，by_episode/return_100 按回合数绘制。
"""

import argparse
from collections import deque
from datetime import datetime
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from torch.utils.tensorboard import SummaryWriter

RUNS = Path(__file__).resolve().parents[1] / "runs" / "cartpole"


def discounted_returns(rewards, gamma):
    """从回合末尾往前算 G_t = r_t + gamma * G_{t+1}。"""
    returns = []
    g = 0.0
    for reward in reversed(rewards):
        g = reward + gamma * g
        returns.append(g)
    return returns[::-1]


@torch.no_grad()
def rollout(env, policy, seed):
    state, _ = env.reset(seed=seed)
    states, actions, rewards = [], [], []
    while True:
        logits = policy(torch.from_numpy(state))
        action = torch.multinomial(logits.softmax(dim=-1), 1).item()
        states.append(state)
        actions.append(action)
        state, reward, terminated, truncated, _ = env.step(action)
        rewards.append(reward)
        if terminated or truncated:
            return states, actions, rewards


def train(algo, args, run_dir):
    torch.manual_seed(args.seed)
    policy = nn.Sequential(nn.Linear(4, 32), nn.Tanh(), nn.Linear(32, 2))
    policy_opt = torch.optim.Adam(policy.parameters(), lr=0.01)
    if algo == "vpg":
        value = nn.Sequential(
            nn.Linear(4, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )
        value_opt = torch.optim.Adam(value.parameters(), lr=0.01)

    # 初始化价值网络后重置采样随机数，确保两种算法首批轨迹相同。
    torch.manual_seed(args.seed)
    recent = deque(maxlen=100)
    steps = 0
    solved_at = None
    with gym.make("CartPole-v1") as env, SummaryWriter(str(run_dir)) as tb:
        for start in range(0, args.episodes, args.batch_size):
            states, actions, returns = [], [], []
            for i in range(start, min(start + args.batch_size, args.episodes)):
                seed = args.seed if i == 0 else None
                obs, acts, rewards = rollout(env, policy, seed)
                states.extend(obs)
                actions.extend(acts)
                returns.extend(discounted_returns(rewards, args.gamma))

                steps += len(rewards)
                recent.append(sum(rewards))
                tb.add_scalar("train/episode_return", recent[-1], steps)
                if len(recent) == 100:
                    avg = sum(recent) / 100
                    tb.add_scalar("train/return_100", avg, steps)
                    tb.add_scalar("by_episode/return_100", avg, i + 1)
                    if solved_at is None and avg >= 475:
                        solved_at = (i + 1, steps)

            states = torch.from_numpy(np.array(states))
            actions = torch.tensor(actions)
            g = torch.tensor(returns, dtype=torch.float32)

            # REINFORCE 直接用 G。VPG 减去更新前的 V(s)，策略梯度不传给 V。
            weights = g
            if algo == "vpg":
                weights = g - value(states).squeeze(-1).detach()

            dist = Categorical(logits=policy(states))
            policy_loss = -(dist.log_prob(actions) * weights).mean()
            policy_opt.zero_grad()
            policy_loss.backward()
            policy_opt.step()
            tb.add_scalar("loss/policy", policy_loss.item(), steps)
            tb.add_scalar("train/entropy", dist.entropy().mean().item(), steps)
            tb.add_scalar("train/weight_std", weights.std().item(), steps)

            # 仅 VPG 需要学习基线，用本批的蒙特卡洛回报拟合 V(s)。
            if algo == "vpg":
                for _ in range(10):
                    value_loss = (value(states).squeeze(-1) - g).square().mean()
                    value_opt.zero_grad()
                    value_loss.backward()
                    value_opt.step()
                tb.add_scalar("loss/value", value_loss.item(), steps)

    checkpoint = {
        "policy": policy.state_dict(),
        "algo": algo,
        "args": vars(args),
    }
    if algo == "vpg":
        checkpoint["value"] = value.state_dict()
    torch.save(checkpoint, run_dir / "final.pt")
    print(
        f"{algo} seed={args.seed} steps={steps} "
        f"last_{len(recent)}={sum(recent) / len(recent):.1f} "
        f"first_475(episode, steps)={solved_at}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--algo", choices=["reinforce", "vpg", "both"], default="both"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--gamma", type=float, default=0.99)
    args = parser.parse_args()
    if args.episodes < 1 or args.batch_size < 1 or not 0 <= args.gamma <= 1:
        parser.error("episodes 和 batch-size 必须为正，gamma 必须在 [0, 1] 内")

    torch.set_num_threads(1)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    algos = ["reinforce", "vpg"] if args.algo == "both" else [args.algo]
    for algo in algos:
        train(algo, args, RUNS / f"{algo}_seed{args.seed}_{stamp}")


if __name__ == "__main__":
    main()

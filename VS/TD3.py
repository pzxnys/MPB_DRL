# -*- coding: utf-8 -*-
"""
TD3
- 保存 CSV（与你原示例一致）
- 仅保存最佳模型（按 SR@50, SR@100, episode_return 的字典序）
- 新增 test()：确定性评测（零噪声），写测试 CSV
"""
import os, csv, math, random, json
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
import matplotlib.pyplot as plt

from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel
from mlagents_envs.side_channel.float_properties_channel import FloatPropertiesChannel

# ----------------------------
# 1) 空间定义与判据
# ----------------------------
IDX_RELPOS_X   = 0
IDX_RELPOS_Z   = 1
IDX_ANGLEDIFF  = 2
IDX_V_SELF0    = 3
IDX_V_SELF1    = 4
IDX_V_SELF2    = 5
IDX_W_SELF0    = 6
IDX_W_SELF1    = 7
IDX_W_SELF2    = 8
IDX_OBS_SAFE   = 9
IDX_IN_WINDOW  = 10
OBS_DIM = 11

ACT_DIM   = 3
ACT_BOUND = 1.0
RELPOS_DENORM = 1358.0

WINDOW_DIST  = 20.0
WINDOW_ANG   = 90.0
SUCCESS_DIST = 1.0
SUCCESS_ANG  = 2.5   # ← 更严角度

# 训练步长与超时惩罚
MAX_STEPS_PER_EPISODE = 1000
TIMEOUT_PENALTY       = -5.0

# ----------------------------
# 2) TD3 超参
# ----------------------------
GAMMA         = 0.99
POLYAK_TAU    = 0.005
ACTOR_LR      = 2e-4
CRITIC_LR     = 3e-4
HIDDEN        = 128

BATCH_SIZE    = 128
REPLAY_SIZE   = 8_000_000
START_STEPS   = 8000
UPDATE_AFTER  = 50_000
UPDATE_EVERY  = 1
UPDATES_PER_STEP = 2
POLICY_DELAY  = 2
TARGET_POLICY_NOISE = 0.10
TARGET_NOISE_CLIP   = 0.30

os.makedirs("checkpoints", exist_ok=True)
best_actor_path = "checkpoints/td3_nrbest_actor001.pth"
best_critic_path = "checkpoints/td3_nrbest_critic001.pth"
best_meta_path = "checkpoints/td3_nrbest_meta001.json"

def exploration_std(step, max_steps):
    """策略输出上的探索噪声：前 60% 线性 0.25 → 0.03，之后 0.03"""
    frac = min(1.0, step / (max_steps * 0.6))
    return 0.25 + (0.03 - 0.25) * frac

# ----------------------------
# Utils
# ----------------------------
def angle_deg_from_norm(norm_angle):   # [-1,1] → [0,180]
    return abs(norm_angle) * 180.0

def dist_from_relpos(rx, rz):          # 归一化 → 米
    return math.hypot(rx, rz) * RELPOS_DENORM

def safe_mean(xs): return float(np.mean(xs)) if len(xs) else 0.0

# ----------------------------
# Unity wrapper
# ----------------------------
class WorldEnv:
    def __init__(self, file_name="./u3d/ubuntu_boat.x86_64", worker_id=31,
                 time_scale=300.0, frame_rate=-1):
        self.channel = EngineConfigurationChannel()
        self.float_channel = FloatPropertiesChannel()
        self.env = UnityEnvironment(
            file_name=file_name,
            worker_id=worker_id,
            no_graphics=True,
            side_channels=[self.channel, self.float_channel],
            timeout_wait=60,
            additional_args=["-batchmode"]
        )
        self.channel.set_configuration_parameters(
            time_scale=time_scale,
            target_frame_rate=frame_rate
        )
        self.env.reset()
        self.behavior_name = list(self.env.behavior_specs.keys())[0]
        self.spec = self.env.behavior_specs[self.behavior_name]
        self.state = None

    def reset(self):
        self.env.reset()
        ds, _ = self.env.get_steps(self.behavior_name)
        self.state = ds.obs[0][0].astype(np.float32)
        return self.state

    def _compute_flags(self, s):
        rx, rz = s[IDX_RELPOS_X], s[IDX_RELPOS_Z]
        dist_m = dist_from_relpos(rx, rz)
        ang_deg = angle_deg_from_norm(s[IDX_ANGLEDIFF])
        in_window_20_90 = (dist_m <= WINDOW_DIST) and (ang_deg <= WINDOW_ANG)
        success_1_2p5   = (dist_m <= SUCCESS_DIST) and (ang_deg <= SUCCESS_ANG)
        return dist_m, ang_deg, in_window_20_90, success_1_2p5

    def step(self, action):
        throttle, steer, strafe = action
        self.env.set_actions(self.behavior_name, action[np.newaxis, :])
        self.env.step()
        ds, ts = self.env.get_steps(self.behavior_name)
        done = len(ts) > 0
        self.state = (ts.obs[0][0] if done else ds.obs[0][0]).astype(np.float32)

        dist_m, ang_deg, in_window, success = self._compute_flags(self.state)
        obs_safe = float(self.state[IDX_OBS_SAFE])

        info = {
            "dist_m": dist_m,
            "ang_deg": ang_deg,
            "in_window_20_90": int(in_window),
            "success": int(success),
            "obs_safe": obs_safe,
            "act_l1": (abs(throttle) + abs(steer) + abs(strafe)),
        }
        return self.state, 0.0, done, info

    def close(self): self.env.close()

# ----------------------------
# TD3 Networks
# ----------------------------
class Actor(nn.Module):
    def __init__(self, s_dim, a_dim, max_action):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(s_dim, HIDDEN), nn.ReLU(),
            nn.Linear(HIDDEN, HIDDEN), nn.ReLU(),
            nn.Linear(HIDDEN, a_dim), nn.Tanh()
        )
        self.max_action = max_action
        if isinstance(self.net[-2], nn.Linear):
            nn.init.uniform_(self.net[-2].weight, -1e-3, 1e-3)
            nn.init.uniform_(self.net[-2].bias,   -1e-3, 1e-3)

    def forward(self, s):
        return self.net(s) * self.max_action

class Critic(nn.Module):
    def __init__(self, s_dim, a_dim):
        super().__init__()
        self.q1 = nn.Sequential(
            nn.Linear(s_dim + a_dim, HIDDEN), nn.ReLU(),
            nn.Linear(HIDDEN, HIDDEN), nn.ReLU(),
            nn.Linear(HIDDEN, 1)
        )
        self.q2 = nn.Sequential(
            nn.Linear(s_dim + a_dim, HIDDEN), nn.ReLU(),
            nn.Linear(HIDDEN, HIDDEN), nn.ReLU(),
            nn.Linear(HIDDEN, 1)
        )

    def forward(self, s, a):
        sa = torch.cat([s, a], dim=1)
        return self.q1(sa), self.q2(sa)

    def q1_only(self, s, a):
        sa = torch.cat([s, a], dim=1)
        return self.q1(sa)

# ----------------------------
# Replay Buffer + Episode Cache
# ----------------------------
class ReplayBuffer:
    def __init__(self, s_dim, a_dim, size):
        self.s_buf  = np.zeros((size, s_dim), dtype=np.float32)
        self.a_buf  = np.zeros((size, a_dim), dtype=np.float32)
        self.r_buf  = np.zeros((size, 1),     dtype=np.float32)
        self.ns_buf = np.zeros((size, s_dim), dtype=np.float32)
        self.d_buf  = np.zeros((size, 1),     dtype=np.float32)
        self.ptr, self.size, self.max_size = 0, 0, size

    def add(self, s, a, r, ns, d):
        self.s_buf[self.ptr]  = s
        self.a_buf[self.ptr]  = a
        self.r_buf[self.ptr]  = r
        self.ns_buf[self.ptr] = ns
        self.d_buf[self.ptr]  = d
        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def sample(self, batch):
        idx = np.random.randint(0, self.size, size=batch)
        return dict(
            s  = torch.as_tensor(self.s_buf[idx]),
            a  = torch.as_tensor(self.a_buf[idx]),
            r  = torch.as_tensor(self.r_buf[idx]),
            ns = torch.as_tensor(self.ns_buf[idx]),
            d  = torch.as_tensor(self.d_buf[idx]),
        )

class EpisodeCache:
    def __init__(self):
        self.s, self.a, self.r, self.ns, self.d, self.succ = [], [], [], [], [], []
    def store(self, s, a, r, ns, d, succ):
        self.s.append(s); self.a.append(a); self.r.append(r); self.ns.append(ns); self.d.append(d); self.succ.append(succ)
    def clear(self):
        self.s.clear(); self.a.clear(); self.r.clear(); self.ns.clear(); self.d.clear(); self.succ.clear()


def compute_dense_reward(prev_dist, cur_dist, prev_ang, cur_ang, info, step_count):
    r=0

    return r

# ----------------------------
# TD3 Agent
# ----------------------------
class TD3Agent:
    def __init__(self, s_dim, a_dim, a_max, device):
        self.device = device
        self.actor = Actor(s_dim, a_dim, a_max).to(device)
        self.actor_targ = Actor(s_dim, a_dim, a_max).to(device)
        self.actor_targ.load_state_dict(self.actor.state_dict())

        self.critic = Critic(s_dim, a_dim).to(device)
        self.critic_targ = Critic(s_dim, a_dim).to(device)
        self.critic_targ.load_state_dict(self.critic.state_dict())

        self.pi_optim = torch.optim.Adam(self.actor.parameters(), lr=ACTOR_LR)
        self.q_optim  = torch.optim.Adam(self.critic.parameters(), lr=CRITIC_LR)

        self.a_max = a_max
        self.total_updates = 0

    @torch.no_grad()
    def act(self, s, expl_std=0.1):
        s = torch.as_tensor(s, dtype=torch.float32, device=self.device).unsqueeze(0)
        a = self.actor(s).cpu().numpy()[0]
        if expl_std > 0:
            a = np.clip(a + np.random.randn(*a.shape)*expl_std, -self.a_max, self.a_max)
        return a

    def update(self, rb, batch_size, policy_delay=2):
        data = rb.sample(batch_size)
        s  = data['s'].to(self.device)
        a  = data['a'].to(self.device)
        r  = data['r'].to(self.device)
        ns = data['ns'].to(self.device)
        d  = data['d'].to(self.device)

        with torch.no_grad():
            noise = (torch.randn_like(a) * TARGET_POLICY_NOISE).clamp(-TARGET_NOISE_CLIP, TARGET_NOISE_CLIP)
            na = (self.actor_targ(ns) + noise).clamp(-self.a_max, self.a_max)
            nq1, nq2 = self.critic_targ(ns, na)
            nq = torch.min(nq1, nq2)
            target_q = r + (1.0 - d) * GAMMA * nq

        q1, q2 = self.critic(s, a)
        critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
        self.q_optim.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
        self.q_optim.step()

        self.total_updates += 1
        if self.total_updates % policy_delay == 0:
            a_pred = self.actor(s)
            actor_loss = - self.critic.q1_only(s, a_pred).mean()
            self.pi_optim.zero_grad()
            actor_loss.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
            self.pi_optim.step()

            with torch.no_grad():
                for p, tp in zip(self.actor.parameters(), self.actor_targ.parameters()):
                    tp.data.mul_(1.0 - POLYAK_TAU).add_(POLYAK_TAU * p.data)
                for p, tp in zip(self.critic.parameters(), self.critic_targ.parameters()):
                    tp.data.mul_(1.0 - POLYAK_TAU).add_(POLYAK_TAU * p.data)

# ----------------------------
# 训练
# ----------------------------
def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = WorldEnv(file_name="../u3d/ubuntu_boat.x86_64", worker_id=22, time_scale=300.0, frame_rate=-1)
    agent = TD3Agent(OBS_DIM, ACT_DIM, ACT_BOUND, device)
    rb = ReplayBuffer(OBS_DIM, ACT_DIM, REPLAY_SIZE)
    ep_cache = EpisodeCache()

    random.seed(42); np.random.seed(42); torch.manual_seed(42)

    NUM_EPISODES = 2500
    MAX_ENV_STEPS = NUM_EPISODES * MAX_STEPS_PER_EPISODE

    log_csv = "./file/td3_nr_001.csv"
    os.makedirs(os.path.dirname(log_csv) or ".", exist_ok=True)
    with open(log_csv, "w", newline="") as f:
        csv.writer(f).writerow(["episode", "steps", "return", "succ(<=1m&<=2.5deg)", "min_dist_d", "min_dist_a", "avg_ang_deg", "expl_std"])

    returns, successes, lengths = [], [], []
    total_env_steps = 0

    # best model tracking (按 SR@50, SR@100, episode_return)

    best_key = (-1.0, -1.0, -1e18)

    def maybe_save_best(ep, returns_list, successes_list):
        nonlocal best_key
        sr50 = safe_mean(successes_list[-50:]) if len(successes_list) else 0.0
        sr100 = safe_mean(successes_list[-100:]) if len(successes_list) else 0.0
        ep_ret = returns_list[-1] if len(returns_list) else -1e18
        cur_key = (float(sr50), float(sr100), float(ep_ret))
        if cur_key > best_key:
            best_key = cur_key
            torch.save(agent.actor.state_dict(), best_actor_path)
            torch.save(agent.critic.state_dict(), best_critic_path)
            with open(best_meta_path, "w") as jf:
                json.dump({"episode": ep, "sr50": sr50, "sr100": sr100, "return": ep_ret}, jf, indent=2)
            print(f"[Best saved] ep={ep} SR@50={sr50:.3f} SR@100={sr100:.3f} Ret={ep_ret:.2f}")

    for ep in range(1, NUM_EPISODES+1):
        s = env.reset()
        ep_cache.clear()

        prev_dist = dist_from_relpos(s[IDX_RELPOS_X], s[IDX_RELPOS_Z])
        prev_ang  = angle_deg_from_norm(s[IDX_ANGLEDIFF])

        done = False
        ep_ret = 0.0
        min_dist = 1e9
        min_dist_ang = 180.0
        ang_hist = []
        step_count = 0
        succ_flag = 0

        while not done:
            step_count += 1
            total_env_steps += 1

            if total_env_steps < START_STEPS:
                a = np.random.uniform(-ACT_BOUND, ACT_BOUND, size=ACT_DIM)
            else:
                a = agent.act(s, expl_std=exploration_std(total_env_steps, MAX_ENV_STEPS))

            ns, _, done_unity, info = env.step(a)

            cur_dist = info["dist_m"]
            cur_ang  = info["ang_deg"]
            succ     = info["success"]

            r = compute_dense_reward(prev_dist, cur_dist, prev_ang, cur_ang, info, step_count)

            if succ:
                frac_remain = 1.0 - (step_count / MAX_STEPS_PER_EPISODE)
                r =10
                succ_flag = 1
                done = True
            else:
                done = bool(done_unity)

            if not done and step_count >= MAX_STEPS_PER_EPISODE:
                done = True
                r =0

            rb.add(s, a, r, ns, float(done))
            ep_cache.store(s, a, r, ns, float(done), succ)

            ep_ret += r
            if cur_dist < min_dist:
                min_dist = cur_dist
                min_dist_ang = cur_ang
            ang_hist.append(cur_ang)

            s = ns
            prev_dist, prev_ang = cur_dist, cur_ang

            if total_env_steps >= UPDATE_AFTER and total_env_steps % UPDATE_EVERY == 0:
                for _ in range(UPDATES_PER_STEP):
                    agent.update(rb, BATCH_SIZE, policy_delay=POLICY_DELAY)

        returns.append(ep_ret)
        successes.append(float(succ_flag))
        lengths.append(step_count)

        with open(log_csv, "a", newline="") as f:
            csv.writer(f).writerow([ep, step_count, ep_ret, succ_flag, min_dist, min_dist_ang, safe_mean(ang_hist), exploration_std(total_env_steps, MAX_ENV_STEPS)])

        # 尝试保存最佳模型（使用 SR@50, SR@100, return）
        maybe_save_best(ep, returns, successes)

        win = 50
        print(f"Ep {ep:4d} | R {ep_ret:8.2f} | SR@{win} {safe_mean(successes[-win:]):.3f} | minD {min_dist:.2f}m | minD_ang {min_dist_ang:.2f}°")

    env.close()

    # 可视化
    ep_axis = np.arange(1, len(returns)+1)
    plt.figure(figsize=(10,4)); plt.plot(ep_axis, returns); plt.grid(True)
    plt.xlabel("Episode"); plt.ylabel("Return"); plt.title("TD3 (tuned for <=2.5°) Returns"); plt.show()

    win = 50
    sr = np.convolve(np.array(successes, dtype=np.float32), np.ones(win)/win, mode="same")
    plt.figure(figsize=(10,4)); plt.plot(ep_axis, sr); plt.ylim(0,1); plt.grid(True)
    plt.xlabel("Episode"); plt.ylabel(f"Success rate (win={win})"); plt.title("Success (≤1m & ≤2.5°)"); plt.show()

# ----------------------------
# test(): 使用最佳 actor 做确定性评测（expl_std=0），写 CSV
# ----------------------------
@torch.no_grad()
def test(checkpoint_dir="checkpoints", actor_name="td3_best_actor.pth",
         env_path="../u3d/ubuntu_boat.x86_64", worker_id=43,
         num_episodes=20, time_scale=300.0):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    actor_path = os.path.join(checkpoint_dir, actor_name)
    if not os.path.exists(actor_path):
        print(f"[test] 未找到最佳模型：{actor_path}，跳过测试。")
        return

    # 载入 agent（只需 actor）
    agent = TD3Agent(OBS_DIM, ACT_DIM, ACT_BOUND, device)
    agent.actor.load_state_dict(torch.load(actor_path, map_location=device))
    agent.actor.eval()

    env = WorldEnv(file_name=env_path, worker_id=worker_id, time_scale=time_scale, frame_rate=-1)

    test_csv = "./file/td3_a_v2_01_test.csv"
    os.makedirs(os.path.dirname(test_csv) or ".", exist_ok=True)
    with open(test_csv, "w", newline="") as f:
        csv.writer(f).writerow(["episode", "steps", "return", "succ(<=1m&<=2.5deg)", "min_dist_m", "min_dist_ang", "avg_ang_deg"])

    succs, rets, steps = [], [], []
    for ep in range(1, num_episodes+1):
        s = env.reset()
        prev_dist = dist_from_relpos(s[IDX_RELPOS_X], s[IDX_RELPOS_Z])
        prev_ang  = angle_deg_from_norm(s[IDX_ANGLEDIFF])

        done = False
        ep_ret = 0.0
        step_count = 0
        succ_flag = 0
        min_dist = 1e9
        min_dist_ang = 180.0
        ang_hist = []

        while not done:
            step_count += 1
            a = agent.act(s, expl_std=0.0)  # 确定性
            ns, _, done_unity, info = env.step(a)

            cur_dist = info["dist_m"]
            cur_ang  = info["ang_deg"]
            r = compute_dense_reward(prev_dist, cur_dist, prev_ang, cur_ang, info, step_count)

            if info["success"]:
                succ_flag = 1
                done = True
            else:
                done = bool(done_unity)

            if not done and step_count >= MAX_STEPS_PER_EPISODE:
                done = True
                r += TIMEOUT_PENALTY

            ep_ret += r
            if cur_dist < min_dist:
                min_dist = cur_dist
                min_dist_ang = cur_ang
            ang_hist.append(cur_ang)

            s = ns
            prev_dist, prev_ang = cur_dist, cur_ang

        succs.append(float(succ_flag)); rets.append(ep_ret); steps.append(step_count)
        with open(test_csv, "a", newline="") as f:
            csv.writer(f).writerow([ep, step_count, ep_ret, succ_flag, min_dist, min_dist_ang, safe_mean(ang_hist)])

        print(f"[TEST] Ep {ep:3d} | succ={succ_flag} | R={ep_ret:8.2f} | steps={step_count:4d} | minD {min_dist:.2f}m")

    env.close()
    print(f"[TEST] Summary: SR={safe_mean(succs):.3f} AvgRet={safe_mean(rets):.2f} AvgSteps={safe_mean(steps):.1f}")
    return {"SR": safe_mean(succs), "AvgRet": safe_mean(rets), "AvgSteps": safe_mean(steps)}

if __name__ == "__main__":
    train()
    # 训练后若存在最佳模型则自动测试一次
    # if os.path.exists("checkpoints/td3_best_actor.pth"):
    #     test(checkpoint_dir="checkpoints", actor_name="td3_best_actor.pth",
    #          env_path="../u3d/ubuntu_boat.x86_64", worker_id=43, num_episodes=20, time_scale=300.0)

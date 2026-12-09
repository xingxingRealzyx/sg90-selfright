"""Train a free-body, orthogonal two-servo get-up policy with clipped PPO."""
import argparse
import hashlib
from importlib import metadata
import json
import os
import time
from itertools import product
from pathlib import Path

import mujoco
import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

from shared import CONTROL_DT, LIMIT, OBS_SIZE, body_up, advance_command, observations, target_angles

ROOT = Path(__file__).parent


class NativePhysics:
    """Batched native MuJoCo rollouts for a machine without NVIDIA CUDA."""
    def __init__(self, model, count, threads):
        from mujoco.rollout import Rollout

        self.model = model
        self.pool = Rollout(nthread=threads)
        self.data = [mujoco.MjData(model) for _ in range(max(threads, 1))]
        self.states = np.zeros((count, 1 + model.nq + model.nv), dtype=np.float64)
        self.qpos = torch.zeros((count, model.nq))
        self.qvel = torch.zeros((count, model.nv))

    def reset(self, ids, qpos, qvel):
        index = ids.numpy()
        self.states[index, 0] = 0
        self.states[index, 1:1+self.model.nq] = qpos.numpy()
        self.states[index, 1+self.model.nq:] = qvel.numpy()
        self.qpos[ids] = qpos
        self.qvel[ids] = qvel

    def step(self, command, substeps):
        states, _ = self.pool.rollout(
            self.model, self.data, self.states, nstep=substeps,
            control=np.asarray(command.numpy()[:, None, :], dtype=np.float64),
        )
        self.states = np.ascontiguousarray(states[:, -1, :])
        self.qpos.copy_(torch.from_numpy(self.states[:, 1:1+self.model.nq]))
        self.qvel.copy_(torch.from_numpy(self.states[:, 1+self.model.nq:]))

    def close(self):
        self.pool.close()


class MjlabPhysics:
    """GPU-batched mjlab Simulator; tensors are direct views of MuJoCo-Warp data."""
    def __init__(self, model, count, device):
        import warp as wp
        from mjlab.sim import MujocoCfg, Simulation, SimulationCfg

        if torch.device(device).type == "cuda":
            # The actor and physics share memory; queue both on Warp's capture-friendly stream.
            stream = wp.get_stream(device)
            torch.cuda.set_stream(torch.cuda.ExternalStream(stream.cuda_stream, device=device))
        opt = MujocoCfg(timestep=model.opt.timestep, iterations=model.opt.iterations,
                        ls_iterations=model.opt.ls_iterations, tolerance=model.opt.tolerance)
        self.sim = Simulation(num_envs=count, cfg=SimulationCfg(mujoco=opt),
                              model=model, device=device)
        self.qpos = self.sim.data.qpos
        self.qvel = self.sim.data.qvel

    def reset(self, ids, qpos, qvel):
        self.sim.reset(ids)
        self.qpos[ids] = qpos
        self.qvel[ids] = qvel
        self.sim.forward()

    def step(self, command, substeps):
        self.sim.data.ctrl.copy_(command)
        for _ in range(substeps):
            self.sim.step()

    def close(self):
        pass


def link_up_z(qpos):
    """World-Z projections of the actual three link axes, with local hip-Y then knee-X."""
    up = body_up(qpos, xp=torch)
    hip, knee = qpos[:, 7], qpos[:, 8]
    middle = up[:, 0] * hip.sin() + up[:, 2] * hip.cos()
    top = middle * knee.cos() - up[:, 1] * knee.sin()
    return torch.stack((up[:, 2], middle, top), dim=-1)


class MeshResetHeight:
    """Drop a CAD robot with its lowest collision feature 2 mm above the ground."""

    def __init__(self, model, device):
        self.points = []
        self.offsets = []
        corners = np.array(list(product((-1., 1.), repeat=3)))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        for name in ("base", "middle", "top"):
            body = model.body(name).id
            self.offsets.append(torch.tensor(model.body_pos[body], device=device, dtype=torch.float32))
            points = []
            for geom in np.flatnonzero((model.geom_bodyid == body) & (model.geom_contype != 0)):
                if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH:
                    mesh = model.geom_dataid[geom]
                    start = model.mesh_vertadr[mesh]
                    local = model.mesh_vert[start:start + model.mesh_vertnum[mesh]]
                else:
                    # Box is exact; the cylinder is conservatively enclosed by its bounding box.
                    center, size = model.geom_aabb[geom].reshape(2, 3)
                    local = center + corners * size
                world = local @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
                points.extend((world - data.xpos[body]) @ data.xmat[body].reshape(3, 3))
            self.points.append(torch.tensor(np.asarray(points), dtype=torch.float32, device=device))

    def __call__(self, state):
        base = body_up(state, xp=torch)
        h, k = state[:, 7], state[:, 8]
        x, y, z = base.unbind(-1)
        middle = torch.stack((x*h.cos() - z*h.sin(), y, x*h.sin() + z*h.cos()), dim=-1)
        x, y, z = middle.unbind(-1)
        top = torch.stack((x, y*k.cos() + z*k.sin(), -y*k.sin() + z*k.cos()), dim=-1)
        hip_z = base @ self.offsets[1]
        knee_z = hip_z + middle @ self.offsets[2]
        floor = (base @ self.points[0].T).amin(1)
        floor = torch.minimum(floor, hip_z + (middle @ self.points[1].T).amin(1))
        floor = torch.minimum(floor, knee_z + (top @ self.points[2].T).amin(1))
        return .002 - floor


class RodWorlds:
    def __init__(self, cfg):
        model = mujoco.MjModel.from_xml_path(str(cfg.model))
        names = [model.joint(i).name for i in range(model.njnt)]
        if names != ["root", "hip", "knee"] or (model.nq, model.nv, model.nu) != (9, 8, 2):
            raise ValueError(f"Unexpected robot layout: {names}, nu={model.nu}")
        if abs(np.dot(model.joint("hip").axis, model.joint("knee").axis)) > 1e-6:
            raise ValueError("Expected orthogonal servo axes")
        self.foot_size = model.geom("foot_plate").size.copy()
        self.mesh_reset = MeshResetHeight(model, cfg.device) if model.nmesh else None
        self.device = cfg.device
        self.count = cfg.envs
        self.steps = round(CONTROL_DT / model.opt.timestep)
        if abs(self.steps * model.opt.timestep - CONTROL_DT) > 1e-8:
            raise ValueError("Control period must contain a whole number of physics steps")
        if cfg.backend == "native":
            self.physics = NativePhysics(model, self.count, cfg.threads)
        else:
            self.physics = MjlabPhysics(model, self.count, self.device)
        self.sent = torch.zeros(self.count, 2, device=self.device)
        self.prev = torch.zeros_like(self.sent)
        self.age = torch.zeros(self.count, dtype=torch.long, device=self.device)
        self.horizon = cfg.episode_steps
        self.reset(torch.arange(self.count, device=self.device))

    def obs(self):
        return observations(self.physics.qpos, self.physics.qvel, self.sent, self.prev, xp=torch)

    def reset(self, ids):
        n = len(ids)
        if not n:
            return
        state = torch.zeros(n, 9, device=self.device)
        velocity = torch.zeros(n, 8, device=self.device)
        rand = lambda *shape: torch.rand(*shape, device=self.device)
        # Four faces of the rod, with slight off-axis rotations and both mid-fall and upright starts.
        kind = rand(n)
        tilt = torch.where(kind < .65, 1.57 + .15 * (rand(n) - .5),
                           torch.where(kind < .82, .12 * rand(n), 1.45 * rand(n)))
        heading = torch.randint(4, (n,), device=self.device) * (np.pi / 2) + .15 * (rand(n) - .5)
        axis = torch.stack((heading.cos(), heading.sin()), dim=-1)
        state[:, 3] = torch.cos(tilt / 2)
        state[:, 4:6] = torch.sin(tilt / 2)[:, None] * axis
        state[:, 7:] = .12 * (rand(n, 2) - .5)
        velocity[:, 3:5] = axis * ((rand(n) - .5) * torch.where(kind < .65, .35, 4.))[:, None]
        # Place the tilted foot and three segments above the floor before the first contact.
        if self.mesh_reset is not None:
            state[:, 2] = self.mesh_reset(state)
        else:
            up = body_up(state, xp=torch)
            segment_z = link_up_z(state)
            heights = torch.cumsum(segment_z * state.new_tensor([.040, .050, .054]), dim=-1)
            foot = (torch.abs(up) * state.new_tensor(self.foot_size)).sum(dim=-1)
            state[:, 2] = torch.maximum(foot, .018 - torch.min(heights, dim=-1).values) + .002
        self.physics.reset(ids, state, velocity)
        self.sent[ids] = 0
        self.prev[ids] = 0
        self.age[ids] = 0

    def step(self, action):
        self.prev = self.sent
        self.sent = advance_command(self.sent, action, xp=torch)
        self.physics.step(target_angles(self.sent), self.steps)
        q, v = self.physics.qpos, self.physics.qvel
        cos_tilt = link_up_z(q)
        upright = (cos_tilt > np.cos(np.deg2rad(12))).all(dim=1)
        near = torch.exp(-6 * (1 - cos_tilt).mean(dim=1))
        reward = (cos_tilt[:, 0] + cos_tilt.mean(dim=1) + 2.0 * near +
                  4. * upright.float() - .008 * v[:, 3:6].norm(dim=-1).clamp_max(20) -
                  .04 * self.sent.square().mean(dim=1))
        self.age += 1
        ended = self.age >= self.horizon
        terminal_obs = self.obs()
        self.reset(ended.nonzero().flatten())
        return self.obs(), reward, ended, upright, terminal_obs


def make_demos(path, model_path, seed=143, episodes=256, recipe="dual"):
    """Record only successful 3D get-ups produced by the four-face teacher in teachers.py."""
    from teachers import target

    rng = np.random.default_rng(seed)
    samples, labels = [], []
    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)
    substeps = round(CONTROL_DT / model.opt.timestep)
    base_friction = model.geom_friction[:, 0].copy()
    poses = ("front", "back", "right", "left")  # world +X, -X, -Y, +Y (Ry+, Ry-, Rx+, Rx-)
    accepted = dict.fromkeys(poses, 0)
    bodies = [model.body(name).id for name in ("base", "middle", "top")]
    for episode in range(episodes):
        pose = poses[episode % len(poses)]
        sign = 1. if pose in ("front", "right") else -1.
        axis = np.array([0.,1.,0.] if pose in ("front","back") else [1.,0.,0.])
        robust = recipe == "dual_robust"
        theta = sign * rng.uniform(1.50, 1.62)
        if robust:
            jitter = rng.uniform(-.075, .075)
            axis[:2] = [[np.cos(jitter), -np.sin(jitter)], [np.sin(jitter), np.cos(jitter)]] @ axis[:2]
        model.geom_friction[:, 0] = base_friction * rng.uniform(.92, 1.08)
        mujoco.mj_resetData(model, data)
        joints = rng.uniform(-.055, .055, 2)
        data.qpos[:3] = [0., 0., .045]
        data.qpos[3:7] = np.r_[np.cos(theta / 2), axis * np.sin(theta / 2)]
        data.qpos[7:] = joints
        data.ctrl[:] = joints
        mujoco.mj_forward(model, data)
        mujoco.mj_step(model, data, nstep=25 * substeps)
        last = joints / LIMIT
        previous = last.copy()
        episode_obs, episode_actions = [], []
        clock_scale = rng.uniform(.97, 1.03)
        bias = rng.uniform(-.025, .025, 2) if robust else np.zeros(2)
        disturbance = np.zeros(2)
        for t in range(175):
            act = np.asarray(target(pose, t * CONTROL_DT * clock_scale, "dual" if recipe.startswith("dual") else recipe), dtype=float)
            obs = observations(data.qpos, data.qvel, last, previous)
            episode_obs.append(obs)
            episode_actions.append(act)
            if robust and t < 90:
                disturbance = .75 * disturbance + rng.normal(0., .045, 2)
                applied = np.clip(act + disturbance + bias, -1., 1.)
            else:
                applied = act
            previous, last = last, advance_command(last, applied)
            data.ctrl[:] = target_angles(last)
            mujoco.mj_step(model, data, nstep=substeps)
        mujoco.mj_forward(model, data)
        if np.min(data.xmat[bodies,8]) > np.cos(np.deg2rad(10.)) and np.max(abs(data.qvel[3:])) < 1.:
            accepted[pose] += 1
            samples.extend(episode_obs)
            labels.extend(episode_actions)
    if not all(accepted.values()):
        raise RuntimeError(f"Teacher failed on a face: {accepted}")
    # The timed demonstrations end in a single equilibrium. Teach the full nearby
    # basin to return to neutral even after a command error or IMU perturbation.
    n = len(samples) // 2
    yaw = rng.uniform(-np.pi, np.pi, n)
    tilt = rng.uniform(0., np.deg2rad(22.), n)
    up = np.stack((np.cos(yaw) * np.sin(tilt), np.sin(yaw) * np.sin(tilt), np.cos(tilt)), 1)
    last = rng.uniform(-.38, .38, (n, 2))
    previous = last + rng.uniform(-.13, .13, (n, 2))
    stable_examples = np.concatenate((up, rng.uniform(-.3, .3, (n, 3)), last, previous), axis=1)
    samples.extend(stable_examples)
    labels.extend(np.zeros((n, 2)))
    if recipe == "dual_push":
        # Demonstrate neutral while a push is still driving the rod outward, up to its first
        # upper-link ground contact. Inference must infer this transition from the IMU.
        for episode in range(episodes):
            theta = (episode % 4) * np.pi / 2 + rng.uniform(-.08, .08)
            direction = np.array([np.cos(theta), np.sin(theta)])
            push = direction * rng.uniform(.70, .98)
            duration = int(rng.integers(6, 11))
            model.geom_friction[:, 0] = base_friction * rng.uniform(.90, 1.10)
            mujoco.mj_resetData(model, data)
            joints = rng.uniform(-.045, .045, 2)
            data.qpos[7:] = data.ctrl[:] = joints
            mujoco.mj_forward(model, data)
            mujoco.mj_step(model, data, nstep=25 * substeps)
            previous = last = joints / LIMIT
            for t in range(32):
                data.xfrc_applied[bodies[-1], :2] = push if t < duration else 0.
                obs = observations(data.qpos, data.qvel, last, previous)
                samples.extend([obs] * 4)
                labels.extend([np.zeros(2)] * 4)
                previous, last = last, advance_command(last, np.zeros(2))
                data.ctrl[:] = target_angles(last)
                mujoco.mj_step(model, data, nstep=substeps)
                mujoco.mj_forward(model, data)
                if data.xmat[bodies[0], 8] < .35 and any(
                    (c.geom1 == 0 and model.geom_bodyid[c.geom2] in bodies[1:])
                    or (c.geom2 == 0 and model.geom_bodyid[c.geom1] in bodies[1:]) for c in data.contact
                ):
                    break
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, observations=np.asarray(samples, dtype=np.float32),
                        actions=np.asarray(labels, dtype=np.float32))
    print(f"Successful teacher trajectories {accepted}; {len(samples)} labeled transitions -> {path}", flush=True)


def mlp(inputs, hidden, outputs):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.Tanh(), nn.Linear(hidden, hidden),
                         nn.Tanh(), nn.Linear(hidden, outputs))


class ActorCritic(nn.Module):
    def __init__(self, hidden, initial_std):
        super().__init__()
        self.actor = mlp(OBS_SIZE, hidden, 2)
        self.critic = mlp(OBS_SIZE, hidden, 1)
        self.log_std = nn.Parameter(torch.full((2,), float(np.log(initial_std))))
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2.))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.actor[-1].weight, gain=.1)

    def mean(self, obs):
        return self.actor(obs)

    def dist(self, obs):
        return Normal(self.mean(obs), self.log_std.clamp(-3., .6).exp())

    def value(self, obs):
        return self.critic(obs).squeeze(-1)

    def save_actor(self, path):
        arrays = {"mirror": False, "control_dt": CONTROL_DT, "limit_rad": LIMIT}
        for i, layer in enumerate(self.actor[::2]):
            arrays[f"actor_w{i}"] = layer.weight.detach().cpu().numpy()
            arrays[f"actor_b{i}"] = layer.bias.detach().cpu().numpy()
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, **arrays)
        tmp.replace(path)

    def load_actor(self, path):
        with np.load(path, allow_pickle=False) as a, torch.no_grad():
            for i, layer in enumerate(self.actor[::2]):
                layer.weight.copy_(torch.from_numpy(a[f"actor_w{i}"]))
                layer.bias.copy_(torch.from_numpy(a[f"actor_b{i}"]))


def train(cfg):
    torch.set_num_threads(1)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    if cfg.backend == "native" and cfg.device != "cpu":
        raise ValueError("Use --device cpu with the native MuJoCo backend")
    if cfg.envs * cfg.rollout < cfg.minibatches or min(cfg.envs, cfg.rollout, cfg.episode_steps) <= 0:
        raise ValueError("Invalid rollout, environment or minibatch count")
    cfg.output.mkdir(parents=True, exist_ok=True)
    config = dict(vars(cfg), model_sha256=hashlib.sha256(cfg.model.read_bytes()).hexdigest(),
                  init_actor_sha256=hashlib.sha256(cfg.init_actor.read_bytes()).hexdigest() if cfg.init_actor else None,
                  packages={"torch": torch.__version__, "mujoco": mujoco.__version__})
    if cfg.backend == "mjlab":
        config["packages"].update({k: metadata.version(k) for k in ("mjlab", "mujoco-warp", "warp-lang")})
    if torch.device(cfg.device).type == "cuda":
        config.update(gpu=torch.cuda.get_device_name(cfg.device), cuda_runtime=torch.version.cuda)
    (cfg.output / "config.json").write_text(json.dumps(config, default=str, indent=2))
    print(f"backend={cfg.backend} device={cfg.device} envs={cfg.envs}", flush=True)
    worlds = RodWorlds(cfg)
    agent = ActorCritic(cfg.hidden, cfg.initial_std).to(cfg.device)
    if cfg.init_actor:
        agent.load_actor(cfg.init_actor)
    adam = torch.optim.Adam(agent.parameters(), lr=cfg.lr)
    demo_obs = demo_action = None
    if cfg.demos:
        with np.load(cfg.demos, allow_pickle=False) as a:
            demo_obs = torch.as_tensor(a["observations"], dtype=torch.float32, device=cfg.device)
            demo_action = torch.as_tensor(a["actions"], dtype=torch.float32, device=cfg.device)
        if demo_obs.shape != (len(demo_action), OBS_SIZE) or demo_action.shape != (len(demo_obs), 2):
            raise ValueError("Expected demonstration arrays observations [N,10] and actions [N,2]")
        for _ in range(cfg.bc_steps):
            ids = torch.randint(len(demo_obs), (256,), device=cfg.device)
            loss = (agent.mean(demo_obs[ids]).tanh() - demo_action[ids]).square().mean()
            adam.zero_grad()
            loss.backward()
            adam.step()
        agent.save_actor(cfg.output / "imitation.npz")
    obs = worlds.obs()
    steps_per_iteration = cfg.envs * cfg.rollout
    started = time.monotonic()
    optimizer_updates = 0
    with (cfg.output / "progress.jsonl").open("w", buffering=1) as log:
        for iteration in range(1, cfg.iterations + 1):
            rollout = []
            n_upright = torch.zeros((), device=cfg.device)
            reward_sum = torch.zeros((), device=cfg.device)
            with torch.no_grad():
                for _ in range(cfg.rollout):
                    distribution = agent.dist(obs)
                    latent = distribution.sample()
                    log_prob = distribution.log_prob(latent).sum(-1)
                    value = agent.value(obs)
                    next_obs, reward, done, upright, final_obs = worlds.step(latent.tanh())
                    reward_sum += reward.sum()
                    # Timeouts truncate an ongoing task. Bootstrap the final physical state.
                    reward = reward + .985 * done * agent.value(final_obs)
                    rollout.append((obs, latent, log_prob, reward, done, value))
                    n_upright += upright.sum()
                    obs = next_obs
                old_obs, latent, old_logp, rewards, done, old_v = map(torch.stack, zip(*rollout))
                next_value = agent.value(obs)
                gae = torch.zeros_like(next_value)
                advantages = torch.empty_like(rewards)
                for t in reversed(range(cfg.rollout)):
                    alive = (~done[t]).float()
                    delta = rewards[t] + .985 * next_value * alive - old_v[t]
                    gae = delta + .985 * .95 * alive * gae
                    advantages[t] = gae
                    next_value = old_v[t]
                returns = (old_v + advantages).flatten()
                advantages = advantages.flatten()
                advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-6)
            old_obs = old_obs.flatten(0, 1)
            latent = latent.flatten(0, 1)
            old_logp = old_logp.flatten()
            loss_sums = torch.zeros(3, device=cfg.device)
            batch_count = 0
            for _ in range(cfg.epochs):
                permutation = torch.randperm(steps_per_iteration, device=cfg.device)
                for ids in permutation.chunk(cfg.minibatches):
                    distribution = agent.dist(old_obs[ids])
                    logp = distribution.log_prob(latent[ids]).sum(dim=-1)
                    ratio = (logp - old_logp[ids]).exp()
                    gain = torch.minimum(ratio * advantages[ids], ratio.clamp(.8, 1.2) * advantages[ids])
                    value_loss = (agent.value(old_obs[ids]) - returns[ids]).square().mean()
                    policy_loss = -gain.mean()
                    loss = policy_loss + .25 * value_loss - .002 * distribution.entropy().sum(-1).mean()
                    if demo_obs is not None and cfg.bc_weight:
                        j = torch.randint(len(demo_obs), (128,), device=cfg.device)
                        loss += cfg.bc_weight * (agent.mean(demo_obs[j]).tanh() - demo_action[j]).square().mean()
                    adam.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(agent.parameters(), 1.)
                    adam.step()
                    loss_sums += torch.stack((policy_loss, value_loss, loss)).detach()
                    batch_count += 1
            optimizer_updates += batch_count
            policy_avg, value_avg, total_avg = (loss_sums / batch_count).tolist()
            entry = {"iteration": iteration, "steps": iteration * steps_per_iteration,
                     "optimizer_updates": optimizer_updates, "policy_loss": round(policy_avg, 6),
                     "value_loss": round(value_avg, 6), "total_loss": round(total_avg, 6),
                     "mean_reward_per_step": round(reward_sum.item() / steps_per_iteration, 4),
                     "mean_return_target": round(returns.mean().item(), 3),
                     "upright_fraction": round(n_upright.item() / steps_per_iteration, 4),
                     "elapsed_sec": round(time.monotonic() - started, 1)}
            print(json.dumps(entry), file=log)
            if iteration == 1 or iteration % cfg.save_every == 0 or iteration == cfg.iterations:
                agent.save_actor(cfg.output / f"actor_{iteration:04d}.npz")
                agent.save_actor(cfg.output / "actor.npz")
                print(json.dumps(entry), flush=True)
    worlds.physics.close()


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=ROOT / "robot.xml")
    p.add_argument("--backend", choices=("mjlab", "native"), default="mjlab")
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--envs", type=int, default=256)
    p.add_argument("--iterations", type=int, default=160)
    p.add_argument("--rollout", type=int, default=64)
    p.add_argument("--episode-steps", type=int, default=140)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatches", type=int, default=4)
    p.add_argument("--initial-std", type=float, default=.45, help="Gaussian exploration std before tanh")
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--seed", type=int, default=43)
    p.add_argument("--save-every", type=int, default=10)
    p.add_argument("--threads", type=int, default=min(6, os.cpu_count() or 1))
    p.add_argument("--output", type=Path, default=ROOT / "runs" / "ppo")
    p.add_argument("--init-actor", "--init-policy", type=Path)
    p.add_argument("--teacher", choices=("dual", "dual_push", "dual_robust", "hip"), default="dual")
    p.add_argument("--generate-demos", type=Path, help="Generate curriculum demonstrations then exit")
    p.add_argument("--demos", type=Path, help="Optional NPZ with observations and actions")
    p.add_argument("--bc-steps", type=int, default=700)
    p.add_argument("--bc-weight", type=float, default=.3)
    return p.parse_args()


if __name__ == "__main__":
    args = arguments()
    if args.generate_demos:
        make_demos(args.generate_demos, args.model, args.seed, recipe=args.teacher)
    else:
        train(args)

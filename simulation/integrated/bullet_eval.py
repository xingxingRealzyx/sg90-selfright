"""Run a frozen 50 Hz policy in an independent free-base Bullet rigid-body simulation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pybullet as pb

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from shared import CONTROL_DT, LIMIT, advance_command, load_policy, observations, target_angles

XY = {"front": (1., 0.), "back": (-1., 0.), "left": (0., 1.), "right": (0., -1.)}
CASES = tuple(f"{kind}_{k}" for kind in ("floor", "push") for k in XY)
PUSH_AT = np.array([-.0026, 0., .048])
HEAD = np.array([-.0026, 0., .054])
KP, DAMPING, STALL = .9, .02023, .1765
ARMATURE, COULOMB = .000025, .0003
PRE_HOLD, HOLD, PUSH_START, PUSH_DURATION = .4, 1., 1., .16
FORCE_RANGE = (.75, .90)


def matrix(q):
    return np.asarray(pb.getMatrixFromQuaternion(q)).reshape(3, 3)


def random_parameters(seed):
    rng = np.random.default_rng(seed)
    return {"friction_multiplier": rng.uniform(.92, 1.08), "joint_deg": rng.uniform(-3, 3, size=2),
            "push_N": rng.uniform(*FORCE_RANGE)}


def error_deg(axis, xy):
    return float(np.rad2deg(np.arccos(np.clip(axis[:2] @ xy / max(np.linalg.norm(axis[:2]),1e-12), -1, 1))))


def audit_inertia(robot, model):
    report = {}
    link_ids = {pb.getBodyInfo(robot)[0].decode(): -1}
    link_ids.update({pb.getJointInfo(robot,i)[12].decode(): i for i in range(pb.getNumJoints(robot))})
    for node in ET.parse(model).getroot().findall("link"):
        name = node.get("name")
        mass, _, diagonal, origin, quat = pb.getDynamicsInfo(robot, link_ids[name])[:5]
        inertial = node.find("inertial")
        source_mass = float(inertial.find("mass").get("value"))
        origin_spec = inertial.find("origin")
        xyz = np.fromstring(origin_spec.get("xyz","0 0 0"), sep=" ")
        rpy = np.fromstring(origin_spec.get("rpy","0 0 0"), sep=" ")
        coefficients = inertial.find("inertia").attrib
        tensor = np.array([[float(coefficients["i"+a+b] if "i"+a+b in coefficients else coefficients["i"+b+a])
                            for b in "xyz"] for a in "xyz"])
        src_rotation = matrix(pb.getQuaternionFromEuler(rpy))
        target = src_rotation @ tensor @ src_rotation.T
        actual = matrix(quat) @ np.diag(diagonal) @ matrix(quat).T
        if not (np.isclose(source_mass,mass,rtol=1e-7,atol=1e-10) and np.allclose(origin,xyz,rtol=0,atol=1e-8)
                and np.allclose(actual,target,rtol=2e-4,atol=1e-10) and np.all(np.array(diagonal)>0)):
            raise ValueError(f"Bullet URDF inertia import mismatch for {name}: {actual} vs. {target}")
        report[name] = {"mass_kg": mass, "local_COM_m": origin, "principal_inertia_kg_m2": diagonal,
                        "max_URDF_tensor_error_kg_m2": float(np.max(np.abs(actual-target)))}
    return report


class Robot:
    def __init__(self, model, dt, friction):
        pb.resetSimulation()
        pb.setPhysicsEngineParameter(fixedTimeStep=dt, numSolverIterations=80, deterministicOverlappingPairs=1)
        pb.setGravity(0,0,-9.81)
        self.dt = dt
        self.substeps = round(CONTROL_DT/dt)
        if abs(CONTROL_DT-self.substeps*dt)>1e-12:
            raise ValueError("Physics step must divide 20 ms")
        ground = pb.createCollisionShape(pb.GEOM_PLANE, planeNormal=(0,0,1))
        self.ground = pb.createMultiBody(0, ground)
        pb.changeDynamics(self.ground, -1, lateralFriction=1., restitution=0., collisionMargin=.00005)
        self.body = pb.loadURDF(str(model.resolve()), useFixedBase=False,
                                flags=pb.URDF_USE_INERTIA_FROM_FILE | pb.URDF_MAINTAIN_LINK_ORDER)
        joints = [pb.getJointInfo(self.body, i) for i in range(pb.getNumJoints(self.body))]
        active = [j for j in joints if j[2] == pb.JOINT_REVOLUTE]
        if len(joints)!=2 or [j[1].decode() for j in active] != ["hip","knee"]:
            raise ValueError("Expected exactly two revolute joints named hip and knee")
        self.joints = [j[0] for j in active]
        for j,axis in zip(joints, ((0,1,0),(1,0,0))):
            # Joint axes exposed by Bullet are in its inertial frame. Check the URDF link axes independently.
            source = ET.parse(model).getroot().find(f"joint[@name='{j[1].decode()}']")
            if not np.allclose(np.fromstring(source.find("axis").get("xyz"),sep=" "),axis):
                raise ValueError("Unexpected URDF reference axes")
            if not np.allclose(j[8:10],[-LIMIT,LIMIT],atol=.0001):
                raise ValueError("Unexpected joint stops")
        self.audit = audit_inertia(self.body, model)
        self.com, self.inertial_q = pb.getDynamicsInfo(self.body,-1)[3:5]
        self.neg_com, self.inverse_q = pb.invertTransform(self.com, self.inertial_q)
        for j in (-1,*self.joints):
            pb.changeDynamics(self.body,j,lateralFriction=friction,rollingFriction=0.,spinningFriction=0.,
                              restitution=0.,linearDamping=0.,angularDamping=0.,collisionMargin=.00005)
        for j in self.joints:
            pb.changeDynamics(self.body,j,jointDamping=0.)
        # A bounded zero-velocity constraint implements static and kinetic joint friction.
        # Bullet's TORQUE_CONTROL adds a torque separately from this constraint.
        pb.setJointMotorControlArray(self.body,self.joints,pb.VELOCITY_CONTROL,
                                     targetVelocities=[0,0],forces=[COULOMB,COULOMB])

        # A detached inertial rotor coupled only to the relative joint DOF adds exactly
        # 1/2 I*qdot^2. It has no collision geometry or spatial constraint on the base.
        self.rotors = []
        for j in self.joints:
            rotor = pb.createMultiBody(baseMass=0,basePosition=(2+j,0,0),linkMasses=[.001],
                linkCollisionShapeIndices=[-1],linkVisualShapeIndices=[-1],linkPositions=[(0,0,0)],
                linkOrientations=[(0,0,0,1)],linkInertialFramePositions=[(0,0,0)],
                linkInertialFrameOrientations=[(0,0,0,1)],linkParentIndices=[0],
                linkJointTypes=[pb.JOINT_REVOLUTE],linkJointAxis=[(0,0,1)])
            pb.changeDynamics(rotor,0,localInertiaDiagonal=[ARMATURE]*3,jointDamping=0.,angularDamping=0.,linearDamping=0.)
            pb.setJointMotorControl2(rotor,0,pb.VELOCITY_CONTROL,force=0.)
            c = pb.createConstraint(self.body,j,rotor,0,pb.JOINT_GEAR,(0,0,1),(0,0,0),(0,0,0))
            pb.changeConstraint(c,gearRatio=-1.,erp=0.,maxForce=4.)
            self.rotors.append(rotor)

    def reset(self, direction, joints, floor):
        rotation = pb.getQuaternionFromAxisAngle([-direction[1],direction[0],0],np.pi/2) if floor else [0,0,0,1]
        link_position = (0,0,.048 if floor else .004)
        com_pos, com_q = pb.multiplyTransforms(link_position,rotation,self.com,self.inertial_q)
        pb.resetBasePositionAndOrientation(self.body,com_pos,com_q)
        pb.resetBaseVelocity(self.body,[0]*3,[0]*3)
        for j,rotor,q in zip(self.joints,self.rotors,joints):
            pb.resetJointState(self.body,j,q,0.)
            pb.resetJointState(rotor,0,q,0.)
        for _ in range(25*self.substeps):
            self.step(joints)

    def state(self):
        pos,q = pb.getBasePositionAndOrientation(self.body)
        link,q = pb.multiplyTransforms(pos,q,self.neg_com,self.inverse_q)
        R = matrix(q)
        v,w = (np.asarray(a) for a in pb.getBaseVelocity(self.body))
        states = pb.getJointStates(self.body,self.joints)
        qpos = np.r_[link, [q[3],*q[:3]], [s[0] for s in states]]
        qvel = np.r_[v-np.cross(w,R@self.com), R.T@w, [s[1] for s in states]]
        links = pb.getLinkStates(self.body,self.joints,computeLinkVelocity=1,computeForwardKinematics=1)
        rotations = [R,*[matrix(s[5]) for s in links]]
        angles = np.degrees(np.arccos(np.clip([r[2,2] for r in rotations],-1,1)))
        rates = np.array([np.linalg.norm(w),*[np.linalg.norm(s[7]) for s in links]])
        top = np.array(links[-1][4])
        point, head = (top+rotations[-1]@loc for loc in (PUSH_AT,HEAD))
        cs = pb.getContactPoints(self.body,self.ground)
        touches = {c[3] for c in cs if c[8] <= .0002}
        if not np.isfinite(np.r_[qpos,qvel]).all():
            raise FloatingPointError("Nonfinite Bullet state")
        return dict(qpos=qpos,qvel=qvel,axis=R[:,2],angle_deg=angles,speed_rad_s=rates,
                    ground=(-1 in touches, any(i in touches for i in self.joints)),point=point,head=head)

    def step(self, targets, external=None):
        states = pb.getJointStates(self.body,self.joints)
        q = np.array([s[0] for s in states])
        dq = np.array([s[1] for s in states])
        motor = np.clip(KP*(targets-q),-STALL,STALL)
        total = motor - DAMPING*dq
        pb.setJointMotorControlArray(self.body,self.joints,pb.TORQUE_CONTROL,forces=total)
        point = None
        if external is not None:
            top = pb.getLinkState(self.body,self.joints[-1],computeForwardKinematics=1)
            point = np.asarray(top[4])+matrix(top[5])@PUSH_AT
            pb.applyExternalForce(self.body,self.joints[-1],external,point,pb.WORLD_FRAME)
        pb.stepSimulation()
        friction = [s[3] for s in pb.getJointStates(self.body,self.joints)]
        return point, motor, total+friction


def trial(model,actor,case,seed,dt,horizon,force_range):
    p = random_parameters(seed)
    p["push_N"] = force_range[0]+(p["push_N"]-FORCE_RANGE[0])*(force_range[1]-force_range[0])/(FORCE_RANGE[1]-FORCE_RANGE[0])
    floor, name = case.split("_")
    floor = floor == "floor"
    d = np.array(XY[name])
    robot = Robot(model,dt,.8*p["friction_multiplier"])
    joints = np.radians(p["joint_deg"])
    robot.reset(d,joints,floor)
    s = robot.state()
    prev = last = joints/LIMIT
    n = round(horizon/CONTROL_DT)+(0 if floor else round((PUSH_START+PUSH_DURATION)/CONTROL_DT))
    start = s
    qualified = bool(s["ground"][1] and s["angle_deg"][0]>=70 and error_deg(s["axis"],d)<=45) if floor else False
    fall = 0. if qualified else None
    fall_angle = float(s["angle_deg"][0]) if qualified else None
    fall_azimuth = error_deg(s["axis"],d) if qualified else None
    held = None
    continuous = best = 0.
    maximum = float(s["angle_deg"][0]) if floor else 0.
    any_grounded_side = fall is not None
    trace = {k: [] for k in ("timestamps","qpos","qvel","angle_deg","speed_rad_s","upright","ground",
                              "upper_contact","force_world_N","point_world_m","command","local_up","head_world_m",
                              "motor_torque_Nm","total_joint_torque_Nm","force_substep_t","force_substep_world_N",
                              "force_substep_point_world_m")}
    def save(t,s,force,command,motor,total):
        values = (t,s["qpos"],s["qvel"],s["angle_deg"],s["speed_rad_s"],
                  bool(s["ground"][0] and max(s["angle_deg"])<=12 and max(s["speed_rad_s"])<=2),
                  s["ground"],s["ground"][1],force,s["point"],command,
                  observations(s["qpos"],s["qvel"],last,prev)[:3],s["head"],motor,total)
        for key,value in zip(trace,values):
            trace[key].append(value)
    for i in range(n):
        t = i*CONTROL_DT
        if not floor and i==round(PUSH_START/CONTROL_DT):
            qualified = continuous >= PRE_HOLD-1e-9
            continuous=0.
        pulse = not floor and qualified and round(PUSH_START/CONTROL_DT)<=i<round((PUSH_START+PUSH_DURATION)/CONTROL_DT)
        force = np.r_[d*p["push_N"],0.] if pulse else np.zeros(3)
        prev,last = last,advance_command(last,actor(observations(s["qpos"],s["qvel"],last,prev)))
        targets = target_angles(last)
        for j in range(robot.substeps):
            point,motor,total=robot.step(targets,force if pulse else None)
            if j==0:
                save(t,s,force,last,motor,total)
            if pulse:
                trace["force_substep_t"].append(t+j*dt)
                trace["force_substep_world_N"].append(force)
                trace["force_substep_point_world_m"].append(point)
        s=robot.state()
        t=(i+1)*CONTROL_DT
        stable = bool(s["ground"][0] and max(s["angle_deg"])<=12 and max(s["speed_rad_s"])<=2)
        if floor or (qualified and i>=round(PUSH_START/CONTROL_DT)):
            maximum=max(maximum,float(s["angle_deg"][0]))
            if s["ground"][1] and s["angle_deg"][0]>=70:
                any_grounded_side=True
                a=error_deg(s["axis"],d)
                if fall is None and a<=45:
                    fall,fall_angle,fall_azimuth=t,float(s["angle_deg"][0]),a
        if not floor and t<=PUSH_START+1e-9:
            continuous=continuous+CONTROL_DT if stable else 0.
        elif fall is not None and (floor or i>=round((PUSH_START+PUSH_DURATION)/CONTROL_DT)):
            continuous=continuous+CONTROL_DT if stable else 0.
            best=max(best,continuous)
            if held is None and continuous>=HOLD-1e-9:
                held=t
        else:
            continuous=0.
    save(n*CONTROL_DT,s,np.zeros(3),last,np.zeros(2),np.zeros(2))
    if not qualified:
        outcome="invalid_floor_start" if floor else "unstable_before_push"
    elif fall is None:
        outcome="fell_outside_target_sector" if any_grounded_side else "no_confirmed_grounded_fall"
    elif held is None:
        outcome="did_not_recover"
    elif continuous < HOLD-1e-9:
        outcome="recovered_then_lost_hold"
    else:
        outcome="success"
    row=dict(case=case,seed=seed,outcome=outcome,qualified_start=qualified,world_direction_xy=d.tolist(),
             push_N=float(p["push_N"]) if (not floor and qualified) else 0.,
             friction_multiplier=float(p["friction_multiplier"]),initial_joints_deg=p["joint_deg"].tolist(),
             initial_qpos=start["qpos"].tolist(),initial_link_tilts_deg=start["angle_deg"].tolist(),
             initial_ground_contact=list(start["ground"]),initial_tip_height_m=float(start["head"][2]),
             max_base_tilt_deg=maximum,fall_base_tilt_deg=fall_angle,fall_direction_error_deg=fall_azimuth,
             fall_s=fall,completed_hold_s=held,fall_to_held_stand_s=held-fall if held is not None else None,
             final_hold_s=round(continuous,3),max_hold_s=round(best,3),
             final_link_tilts_deg=s["angle_deg"].tolist(),applied_force_physics_steps=len(trace["force_substep_t"]))
    arrays = {k: np.asarray(v) for k,v in trace.items()}
    for k in ("force_substep_world_N","force_substep_point_world_m"):
        arrays[k] = arrays[k].reshape(-1,3)
    return row,arrays,robot.audit


def run_one(job):
    model, policy, case, seed, dt, horizon, force_range, trace_dir, label = job
    if pb.getConnectionInfo()["isConnected"] == 0:
        pb.connect(pb.DIRECT)
    actor = load_policy(policy) if policy else lambda x: np.zeros(2)
    row,trace,audit=trial(model,actor,case,seed,dt,horizon,force_range)
    if trace_dir:
        path=trace_dir/f"{label}-{case}-{seed}.npz"
        np.savez_compressed(path,**trace,engine="PyBullet",case=case,seed=seed,outcome=row["outcome"])
        row["trace_file"]=path.name
    row["controller"]=label
    return row,audit


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path,default=HERE/"robot.urdf")
    parser.add_argument("--policy",type=Path,help="Frozen portable NPZ. Omit for zero-action baseline.")
    parser.add_argument("--compare-zero",action="store_true",help="Run paired centered-target baseline")
    parser.add_argument("--trials",type=int,default=8)
    parser.add_argument("--seed",type=int,default=20261208)
    parser.add_argument("--dt",type=float,default=.001,help="Physics seconds per torque and contact step")
    parser.add_argument("--horizon",type=float,default=6.,help="Recovery seconds after initialization or pulse")
    parser.add_argument("--force-range",type=float,nargs=2,default=FORCE_RANGE,metavar=("MIN_N","MAX_N"))
    parser.add_argument("--cases",nargs="+",choices=CASES,default=CASES)
    parser.add_argument("--jobs",type=int,default=4)
    parser.add_argument("--output",type=Path,default=HERE/"results/bullet-evaluation.json")
    parser.add_argument("--traces",type=Path)
    a=parser.parse_args()
    if a.trials < 1 or a.seed < 0 or a.jobs < 1 or a.horizon < HOLD or a.dt <= 0 or not 0 < a.force_range[0] <= a.force_range[1]:
        parser.error("Invalid test count, seed, horizon, force range or time step")
    if a.traces: a.traces.mkdir(parents=True,exist_ok=True)
    actors = {"policy":a.policy} if a.policy else {"zero":None}
    if a.compare_zero: actors["zero"]=None
    jobs=[(a.model,pol,case,seed,a.dt,a.horizon,tuple(a.force_range),a.traces,label)
          for label,pol in actors.items() for case in a.cases for seed in range(a.seed,a.seed+a.trials)]
    if a.jobs==1:
        results=list(map(run_one,jobs))
    else:
        with ProcessPoolExecutor(max_workers=a.jobs) as pool:
            results=list(pool.map(run_one,jobs))
    records = [r for r,_ in results]
    summary={}
    for label in actors:
        summary[label]={}
        for case in a.cases:
            rows=[r for r in records if r["controller"]==label and r["case"]==case]
            summary[label][case]={"trials":len(rows),"qualified":sum(r["qualified_start"] for r in rows),
               "actual_falls":sum(r["fall_s"] is not None for r in rows),"successes":sum(r["outcome"]=="success" for r in rows)}
        print(label,summary[label],flush=True)
    assets = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted((a.model.parent/"assets").glob("*.stl"))}
    try:
        bullet_version = version("pybullet")
    except PackageNotFoundError:
        bullet_version = "conda-forge bullet-cpp 3.25 / pybullet 3.25"
    report={"engine":"PyBullet DIRECT", "pybullet_distribution":bullet_version,
       "harness_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
       "traces_relative_to_report":os.path.relpath(a.traces,a.output.parent) if a.traces else None, "api_version":pb.getAPIVersion(),"model_sha256":hashlib.sha256(a.model.read_bytes()).hexdigest(),
       "URDF_mesh_sha256":assets,"declared_vs_loaded_inertia":results[0][1],
       "policy_sha256":hashlib.sha256(a.policy.read_bytes()).hexdigest() if a.policy else None,
       "protocol":{"seeds":list(range(a.seed,a.seed+a.trials)),"physics_dt_s":a.dt,"policy_dt_s":CONTROL_DT,
         "recovery_s":a.horizon,"force_range_N":a.force_range,"push_start_s":PUSH_START,"push_duration_s":PUSH_DURATION,
         "point_on_top_link_m":PUSH_AT.tolist(),"head_site_on_top_link_m":HEAD.tolist(),"ground_friction":1.,
         "link_friction":".8 x Uniform(.92,1.08), paired seeds","collision_margin_m":.00005,
         "joint_model":"clamp(.9*(target-q), +/-.1765) - .02023*qdot plus a zero-velocity Coulomb constraint of ±.0003 N m",
         "armature_kg_m2":ARMATURE,"armature_implementation":"Collision-free unit-ratio scalar geared rotors",
         "contact_friction_model":"Bullet lateral Coulomb; rolling/spinning coefficients zero",
         "criteria":"Initial valid floor start or 0.4 s upright before push; grounded fall in target sector ±45° with base tilt >=70°; every link within 12° and 2 rad/s with base touching, continuously for final 1.0 s."},
       "trace_conventions":"qpos = base link frame XYZ world, WXYZ, hip/knee; qvel = origin linear world, angular local, joint rates; forces and control samples apply forward until next sample; actual at every force substep included.",
       "summary":summary,"trials":records}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()

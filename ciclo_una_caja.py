import numpy as np
from coppeliasim_zmqremoteapi_client import RemoteAPIClient
from poses import POSES

client = RemoteAPIClient()
sim = client.require('sim')
W = sim.handle_world

robot = sim.getObject('/UR5')
joints = sim.getObjectsInTree(robot, sim.object_joint_type, 1)

def buscar(alias):
    for h in sim.getObjectsInTree(robot, sim.handle_all, 0):
        if sim.getObjectAlias(h) == alias:
            return h
    raise RuntimeError(f"no encontre {alias}")

cup = buscar('BaxterVacuumCup')
tip = buscar('loopClosureDummy1')
box = sim.getObject('/box1')
ALTO_CAJA = 0.10

try:
    scr = sim.getScript(sim.scripttype_childscript, cup)
    sim.setScriptInt32Param(scr, sim.scriptintparam_enabled, 0)
    print("Script de la ventosa desactivado")
except Exception as e:
    print("OJO: no pude desactivar el script de la ventosa:", e)

# Estado inicial limpio de la caja
sim.setObjectParent(box, -1, True)
sim.setObjectInt32Param(box, sim.shapeintparam_respondable, 1)
sim.setObjectInt32Param(box, sim.shapeintparam_static, 0)

def quintic(q0, qf, T, t):
    s = np.clip(t / T, 0, 1)
    return q0 + (qf - q0) * (10*s**3 - 15*s**4 + 6*s**5)

def q_medido():
    return np.array([sim.getJointPosition(j) for j in joints])

def esperar(seg, hold=None):
    t0 = sim.getSimulationTime()
    while sim.getSimulationTime() - t0 < seg:
        if hold is not None:
            for j, q in zip(joints, hold):
                sim.setJointTargetPosition(j, float(q))
        client.step()

def mover(a, b, T, tol=0.01, extra=1.5):
    qa, qb = np.array(POSES[a]), np.array(POSES[b])
    t0 = sim.getSimulationTime()
    while True:
        t = sim.getSimulationTime() - t0
        for j, q in zip(joints, quintic(qa, qb, T, t)):
            sim.setJointTargetPosition(j, float(q))
        client.step()
        if t >= T:
            break
    t1 = sim.getSimulationTime()
    while sim.getSimulationTime() - t1 < extra:
        for j, q in zip(joints, qb):
            sim.setJointTargetPosition(j, float(q))
        client.step()
        if np.abs(q_medido() - qb).max() < tol:
            break
    diag(b)

def ir_a_pose_y_esperar(nombre, max_s=3.0, tol=0.01):
    qb = np.array(POSES[nombre])
    t0 = sim.getSimulationTime()
    while sim.getSimulationTime() - t0 < max_s:
        for j, q in zip(joints, qb):
            sim.setJointTargetPosition(j, float(q))
        client.step()
        if np.abs(q_medido() - qb).max() < tol:
            break

def diag(nombre):
    err = np.abs(q_medido() - np.array(POSES[nombre]))
    p = sim.getObjectPosition(tip, W)
    c = sim.getObjectPosition(box, W)
    padre = sim.getObjectParent(box)
    pn = sim.getObjectAlias(padre) if padre != -1 else 'mundo'
    print(f"{nombre:18s} err_art max {err.max():.3f} rad (joint {err.argmax()+1}) | "
          f"punta ({p[0]:.3f},{p[1]:.3f},{p[2]:.3f}) | "
          f"caja ({c[0]:.3f},{c[1]:.3f},{c[2]:.3f}) padre: {pn}")

def grab(q_pose):
    # 1) sin colision y sin fisica
    sim.setObjectInt32Param(box, sim.shapeintparam_respondable, 0)
    sim.setObjectInt32Param(box, sim.shapeintparam_static, 1)
    # 2) pegar a la ventosa sin mover la caja
    sim.setObjectParent(box, cup, True)
    # 3) dejar que el brazo se asiente tras el cambio
    esperar(0.5, hold=q_pose)
    # 4) ahora si, centrar la caja bajo la cara de la ventosa
    tp = sim.getObjectPosition(tip, W)
    sim.setObjectPosition(box, [tp[0], tp[1], tp[2] - ALTO_CAJA/2], W)

def release():
    # alinear la caja con el mundo (yaw 0) para que no choque con las vecinas
    sim.setObjectOrientation(box, [0, 0, 0], W)
    sim.setObjectParent(box, -1, True)
    sim.setObjectInt32Param(box, sim.shapeintparam_respondable, 1)
    sim.setObjectInt32Param(box, sim.shapeintparam_static, 0)
    sim.resetDynamicObject(box)

# ---- Arranque en 'home' ----
for j, q in zip(joints, POSES['home']):
    sim.setJointPosition(j, q)

sim.setStepping(True)
sim.startSimulation()
try:
    ir_a_pose_y_esperar('home')
    diag('home')

    t_ini = sim.getSimulationTime()
    mover('home', 'pick_approach', 1.8)
    mover('pick_approach', 'pick', 1.0)
    esperar(0.2, hold=POSES['pick'])
    print("--- grab ---")
    grab(POSES['pick'])
    diag('pick')
    mover('pick', 'pick_approach', 1.0)
    mover('pick_approach', 'via_pallet', 2.0)
    mover('via_pallet', 'place_1_approach', 1.8)
    mover('place_1_approach', 'place_1', 1.0)
    esperar(0.3, hold=POSES['place_1'])
    print("--- release ---")
    release()
    mover('place_1', 'place_1_approach', 1.0)
    t_fin = sim.getSimulationTime()
    esperar(1.0, hold=POSES['place_1_approach'])

    bx, by, bz = sim.getObjectPosition(box, W)
    tx, ty, tz = sim.getObjectPosition(sim.getObject('/place_1'), W)
    print("Caja en:", round(bx, 3), round(by, 3), round(bz, 3))
    print("Error XY (mm):", round(np.hypot(bx - tx, by - ty) * 1000, 1))
    print("Tiempo del ciclo (s):", round(t_fin - t_ini, 1))
finally:
    sim.stopSimulation()
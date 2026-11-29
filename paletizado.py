import csv
import time
import numpy as np
from coppeliasim_zmqremoteapi_client import RemoteAPIClient
from poses import POSES

N_CORRIDAS = 3
N_CAJAS = 8
ALTO_CAJA = 0.10
POS_PICK = [0.5, 0.0, 0.25]
POS_PARKING = [2.0, 0.0, 0.25]     # donde se aparta la plantilla
UMBRAL_XY_MM = 10.0
LEAD = 0.08   # s, retraso medido del lazo de posicion (compensacion feed-forward). LEAD=0 -> sin compensar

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
template = sim.getObject('/box1')

try:
    scr = sim.getScript(sim.scripttype_childscript, cup)
    sim.setScriptInt32Param(scr, sim.scriptintparam_enabled, 0)
except Exception as e:
    print("OJO: no pude desactivar el script de la ventosa:", e)

print(f"LEAD (feed-forward) = {LEAD} s")

# ---------------- utilidades ----------------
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

def mover(a, b, T, run, caja, traj_rows, tol=0.01, extra=1.5):
    """Quintica de a -> b. Comando adelantado LEAD s; la medicion de OE2 usa la
    quintica SIN adelantar. Devuelve (max error articular durante la trayectoria, joint)."""
    qa, qb = np.array(POSES[a]), np.array(POSES[b])
    t0 = sim.getSimulationTime()
    max_err, max_j = 0.0, 0
    while True:
        t = sim.getSimulationTime() - t0
        for j, q in zip(joints, quintic(qa, qb, T, t + LEAD)):   # comando adelantado
            sim.setJointTargetPosition(j, float(q))
        client.step()
        t2 = sim.getSimulationTime() - t0
        qp = quintic(qa, qb, T, t2)                              # plan sin adelantar
        qm = q_medido()
        e = np.abs(qm - qp)
        if e.max() > max_err:
            max_err, max_j = float(e.max()), int(e.argmax()) + 1
        traj_rows.append([run, caja, f"{a}->{b}", round(t2, 4),
                          *[round(float(x), 5) for x in qp],
                          *[round(float(x), 5) for x in qm]])
        if t2 >= T:
            break
    # asentar en la pose final (no cuenta para OE2)
    t1 = sim.getSimulationTime()
    while sim.getSimulationTime() - t1 < extra:
        for j, q in zip(joints, qb):
            sim.setJointTargetPosition(j, float(q))
        client.step()
        if np.abs(q_medido() - qb).max() < tol:
            break
    return max_err, max_j

def ir_a_pose(nombre, max_s=3.0, tol=0.01):
    qb = np.array(POSES[nombre])
    t0 = sim.getSimulationTime()
    while sim.getSimulationTime() - t0 < max_s:
        for j, q in zip(joints, qb):
            sim.setJointTargetPosition(j, float(q))
        client.step()
        if np.abs(q_medido() - qb).max() < tol:
            break

def nueva_caja(nombre):
    """Copia de la plantilla, estatica, en la posicion de recogida."""
    box = sim.copyPasteObjects([template], 0)[0]
    sim.setObjectAlias(box, nombre)
    sim.setObjectParent(box, -1, True)
    sim.setObjectInt32Param(box, sim.shapeintparam_respondable, 1)
    sim.setObjectInt32Param(box, sim.shapeintparam_static, 1)
    sim.setObjectPosition(box, POS_PICK, W)
    sim.setObjectOrientation(box, [0, 0, 0], W)
    return box

def grab(box, q_pose):
    sim.setObjectInt32Param(box, sim.shapeintparam_respondable, 0)
    sim.setObjectInt32Param(box, sim.shapeintparam_static, 1)
    sim.setObjectParent(box, cup, True)
    esperar(0.5, hold=q_pose)
    tp = sim.getObjectPosition(tip, W)
    sim.setObjectPosition(box, [tp[0], tp[1], tp[2] - ALTO_CAJA/2], W)

def release(box):
    sim.setObjectOrientation(box, [0, 0, 0], W)
    sim.setObjectParent(box, -1, True)
    sim.setObjectInt32Param(box, sim.shapeintparam_respondable, 1)
    sim.setObjectInt32Param(box, sim.shapeintparam_static, 0)
    sim.resetDynamicObject(box)

def esperar_stop():
    while sim.getSimulationState() != sim.simulation_stopped:
        time.sleep(0.1)

# ---------------- una caja ----------------
def ciclo(run, k, traj_rows, oe2_rows):
    caja = f"caja{k}"
    place, appr = f"place_{k}", f"place_{k}_approach"
    box = nueva_caja(f"run{run}_{caja}")

    def run_segs(lista):
        for a, b, T in lista:
            e, j = mover(a, b, T, run, caja, traj_rows)
            oe2_rows.append([run, caja, f"{a}->{b}", round(e, 5), j])

    t_ini = sim.getSimulationTime()
    run_segs([('pick_approach', 'pick', 1.0)])
    esperar(0.2, hold=POSES['pick'])
    grab(box, POSES['pick'])
    run_segs([('pick', 'pick_approach', 0.8),
              ('pick_approach', 'via_pallet', 1.8),
              ('via_pallet', appr, 1.4),
              (appr, place, 0.9)])
    esperar(0.3, hold=POSES[place])
    release(box)
    run_segs([(place, appr, 0.9),
              (appr, 'via_pallet', 1.4),
              ('via_pallet', 'pick_approach', 1.8)])
    t_fin = sim.getSimulationTime()

    # --- asentar y medir (fuera del tiempo de ciclo) ---
    esperar(1.0, hold=POSES['pick_approach'])
    bx, by, bz = sim.getObjectPosition(box, W)
    tx, ty, tz = sim.getObjectPosition(sim.getObject(f'/{place}'), W)
    err_xy = float(np.hypot(bx - tx, by - ty) * 1000)
    caida = (bz < tz - 0.03) or (err_xy > 100.0)
    oe2_caja = max(r[3] for r in oe2_rows if r[0] == run and r[1] == caja)
    return box, [run, caja, place, round(err_xy, 2), int(err_xy < UMBRAL_XY_MM),
                 round(bz, 4), int(caida), round(t_fin - t_ini, 2), round(oe2_caja, 5)]

# ---------------- corridas ----------------
res_rows, oe2_rows, traj_rows = [], [], []

for run in range(1, N_CORRIDAS + 1):
    print(f"\n===== CORRIDA {run} =====")
    for j, q in zip(joints, POSES['home']):
        sim.setJointPosition(j, q)
    sim.setStepping(True)
    sim.startSimulation()
    try:
        # plantilla fuera del camino
        sim.setObjectInt32Param(template, sim.shapeintparam_respondable, 0)
        sim.setObjectInt32Param(template, sim.shapeintparam_static, 1)
        sim.setObjectPosition(template, POS_PARKING, W)

        ir_a_pose('home')
        mover('home', 'pick_approach', 1.8, run, 'inicio', traj_rows)

        cajas = []
        for k in range(1, N_CAJAS + 1):
            box, fila = ciclo(run, k, traj_rows, oe2_rows)
            cajas.append(box)
            res_rows.append(fila)
            print(f"  {fila[1]}: err_xy {fila[3]:6.2f} mm | z {fila[5]:.3f} | "
                  f"caida {fila[6]} | ciclo {fila[7]:5.2f} s | OE2 max {fila[8]:.4f} rad")

        mover('pick_approach', 'home', 1.8, run, 'fin', traj_rows)

        fr = [r for r in res_rows if r[0] == run]
        ok = sum(r[4] for r in fr)
        print(f"  >> OE3: {ok}/{N_CAJAS} cajas < {UMBRAL_XY_MM} mm | "
              f"OE4: ciclo medio {np.mean([r[7] for r in fr]):.2f} s, "
              f"caidas {sum(r[6] for r in fr)} | "
              f"OE2: max {max(r[8] for r in fr):.4f} rad")

        try:
            sim.removeObjects(cajas)
        except Exception:
            pass
    finally:
        sim.stopSimulation()
        esperar_stop()
        # dejar la plantilla como estaba
        sim.setObjectParent(template, -1, True)
        sim.setObjectPosition(template, POS_PICK, W)
        sim.setObjectOrientation(template, [0, 0, 0], W)
        sim.setObjectInt32Param(template, sim.shapeintparam_respondable, 1)
        sim.setObjectInt32Param(template, sim.shapeintparam_static, 0)

# ---------------- CSV ----------------
with open('resultados_cajas.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['corrida', 'caja', 'place', 'err_xy_mm', 'cumple_10mm', 'z_final',
                'caida', 'tiempo_ciclo_s', 'oe2_max_rad'])
    w.writerows(res_rows)

with open('oe2_tramos.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['corrida', 'caja', 'tramo', 'err_art_max_rad', 'joint'])
    w.writerows(oe2_rows)

with open('trayectorias.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['corrida', 'caja', 'tramo', 't_s'] +
               [f'q{i}_plan' for i in range(1, 7)] + [f'q{i}_med' for i in range(1, 7)])
    w.writerows(traj_rows)

print("\nCSV escritos: resultados_cajas.csv, oe2_tramos.csv, trayectorias.csv")
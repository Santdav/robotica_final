import numpy as np
from scipy.optimize import least_squares
from coppeliasim_zmqremoteapi_client import RemoteAPIClient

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

tip = buscar('loopClosureDummy1')        # cara de la ventosa (posicion)
flange = sim.getObject('/UR5/joint/link/joint/link/joint/link/joint/link/joint/link/joint/link/connection')  # orientacion

HOLGURA = 0.002   # 2 mm sobre la cara de la caja

def fk(q):
    for j, a in zip(joints, q):
        sim.setJointPosition(j, float(a))
    p = np.array(sim.getObjectPosition(tip, W))
    m = sim.getObjectMatrix(flange, W)
    return p, np.array([m[2], m[6], m[10]])

def residuo(q, obj, q_ref, w_ori, w_reg):
    p, z = fk(q)
    return np.concatenate([p - obj,
                           w_ori * (z - np.array([0, 0, -1])),
                           w_reg * (q - q_ref)])

def resolver(nombre, obj, q_prev, w_ori=0.3, w_reg=0.02):
    obj = np.array(obj, dtype=float)
    r = least_squares(residuo, q_prev, args=(obj, q_prev, w_ori, w_reg),
                      bounds=(-2*np.pi, 2*np.pi), xtol=1e-10, ftol=1e-10)
    q = r.x
    p, z = fk(q)
    err = np.linalg.norm(p - obj) * 1000
    print(f"{nombre:16s} err {err:5.2f} mm | Z {z.round(2)} | salto max {np.abs(q - q_prev).max():.2f} rad")
    return q

def pos(n):
    return np.array(sim.getObjectPosition(sim.getObject(n), W))

# Semilla: la solucion de pick que ya tenias
q_seed = np.array([-1.7926, 0.0495, 1.8435, -0.3222, -1.5708, 0.221])

# La cara de la ventosa toca la cara superior de la caja: centro + 0.05
POSES = {}
POSES['pick'] = resolver('pick', pos('/pick') + [0, 0, 0.05 + HOLGURA], q_seed)
POSES['pick_approach'] = resolver('pick_approach', pos('/pick') + [0, 0, 0.25], POSES['pick'])
POSES['via_pallet'] = resolver('via_pallet', pos('/via_pallet'), POSES['pick_approach'])
POSES['home'] = resolver('home', [0.35, 0.25, 0.55], POSES['pick_approach'])

prev = POSES['via_pallet']
for i in range(1, 9):
    c = pos(f'/place_{i}')
    POSES[f'place_{i}_approach'] = resolver(f'place_{i}_appr', c + [0, 0, 0.05 + 0.15], prev)
    POSES[f'place_{i}'] = resolver(f'place_{i}', c + [0, 0, 0.05 + HOLGURA], POSES[f'place_{i}_approach'])
    prev = POSES[f'place_{i}_approach']

# Deja el robot en 'pick' para verificar visualmente
fk(POSES['pick'])

with open('poses.py', 'w') as f:
    f.write("POSES = {\n")
    for k, v in POSES.items():
        f.write(f"    '{k}': {[round(float(x), 4) for x in v]},\n")
    f.write("}\n")
print("poses.py escrito. El robot quedo en 'pick': revisa de lado que la ventosa apoye en la caja.")
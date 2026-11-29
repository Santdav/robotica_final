from coppeliasim_zmqremoteapi_client import RemoteAPIClient

client = RemoteAPIClient()
sim = client.require('sim')

# Robot y articulaciones
robot = sim.getObject('/UR5')
joints = sim.getObjectsInTree(robot, sim.object_joint_type, 1)
print("Joints encontrados:", len(joints))
for j in joints:
    print("  ", sim.getObjectAlias(j), round(sim.getJointPosition(j), 3))

# Objetos de la escena
nombres = ['/pallet', '/conveyor', '/box1', '/sensor', '/pick', '/pick_approach', '/via_pallet']
nombres += [f'/place_{i}' for i in range(1, 9)]
for n in nombres:
    try:
        h = sim.getObject(n)
        print("OK  ", n, [round(v, 3) for v in sim.getObjectPosition(h, sim.handle_world)])
    except Exception as e:
        print("FALTA", n)
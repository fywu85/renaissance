"""Right Shadow E3M5 and free, internally articulated 3×3×3 puzzle."""

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import cached_property
from itertools import combinations, product
from pathlib import Path

import mujoco
import numpy as np

ASSETS = Path(__file__).resolve().parent / "assets"

SIDE = 0.019
BEVEL = 0.001425
PITCH = SIDE + 0.00012  # Clearance between neighboring cubelets.
CUBE_MASS = 0.0685
FACES = "URFDLB"
NORMALS = np.array([(0, 0, 1), (1, 0, 0), (0, -1, 0), (0, 0, -1), (-1, 0, 0), (0, 1, 0)])
RGBA = [
    (0.95, 0.95, 0.95, 1),
    (0.80, 0.035, 0.025, 1),
    (0, 0.55, 0.15, 1),
    (1.0, 0.82, 0.04, 1),
    (1.0, 0.31, 0.025, 1),
    (0.03, 0.20, 0.8, 1),
]
FINGERS = ("TH", "FF", "MF", "RF", "LF")
CELLS = np.array([c for c in product((-1, 0, 1), repeat=3) if any(c)])
CUBE_NAMES = tuple("cube_" + "".join(f for f, n in zip(FACES, NORMALS) if n @ c == 1) for c in CELLS)
CONTACT_REF = (0.010, 1.0)
CONTACT_IMP = (0.90, 0.98, 0.001, 0.5, 2.0)


@dataclass(frozen=True)
class HandDescription:
    root: str
    actuators: tuple[str, ...]
    joints: tuple[str, ...]
    pads: tuple[str, ...]
    excludes: tuple[tuple[str, str], ...]
    links: tuple[str, ...]


HAND_DIR = ASSETS / "shadow_hand"
PALM_ORIGIN = np.array([0.0, 0.040, 0.112])
NOMINAL_RELEASE = PALM_ORIGIN + [-0.006, 0.062, 0.046]
PAD_NAMES = tuple("rh_" + finger.lower() + "distal" for finger in FINGERS)


@dataclass(frozen=True)
class Physics:
    sim_dt: float = 0.002
    substeps: int = 10
    detent_kappa: float = 0.002

    @property
    def control_dt(self):
        return self.sim_dt * self.substeps


PHYSICS = Physics()
OPEN_TARGET = np.zeros(20)
OPEN_TARGET[1] = 0.074  # compensate gravity at the wrist


@dataclass
class Scene:
    model: mujoco.MjModel
    hand: HandDescription
    hand_qpos: np.ndarray
    hand_dofs: np.ndarray
    actuators: np.ndarray
    pads: np.ndarray
    pad_bodies: np.ndarray
    core: int
    free_qpos: int
    bodies: np.ndarray
    geoms: np.ndarray
    cube_qpos: np.ndarray
    cube_dofs: np.ndarray
    centers: np.ndarray
    sticker_colors: dict[int, np.ndarray]

    @cached_property
    def pad_cube_pairs(self):
        """Signed pad number for each pad–cubelet geom pair, positive when force acts on the pad."""
        pairs = np.zeros((self.model.ngeom, self.model.ngeom), dtype=np.int8)
        for number, pad in enumerate(self.pads, 1):
            pairs[self.geoms, pad] = number
            pairs[pad, self.geoms] = -number
        return pairs

    @cached_property
    def _cube_support_pairs(self):
        # Geometry ownership is fixed for the compiled scene. Floor contact takes
        # precedence when the hand and the plane both touch the cube.
        model = self.model
        roots = model.body_rootid[model.geom_bodyid]
        cube = roots == self.core
        support = np.zeros(model.ngeom, dtype=np.uint8)
        support[roots == model.body(self.hand.root).id] = 1
        support[model.geom("catch_plane").id] = 2
        pairs = np.zeros((model.ngeom, model.ngeom), dtype=np.uint8)
        pairs[cube, :] = support
        pairs[:, cube] = support[:, None]
        return pairs

    def supports_cube(self, data):
        """Whether the cube contacts the OEM hand and is clear of the catch plane."""
        contacts = data.contact
        pairs = contacts.geom
        support = self._cube_support_pairs[pairs[:, 0], pairs[:, 1]]
        return bool(support.max(where=contacts.efc_address >= 0, initial=0) == 1)

    def hand_support_load(self, data):
        """Sum hand–cube normal loads in newtons, returning None during flight or floor contact."""
        contacts = data.contact
        a, b = contacts.geom.T
        support = self._cube_support_pairs[a, b]
        address = contacts.efc_address
        active = address >= 0
        if support.max(where=active, initial=0) != 1:
            return None
        carrying = (support == 1) & active
        if self.model.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC:
            # The first constraint row of each elliptic contact is its normal force.
            return float(np.maximum(0.0, data.efc_force[address[carrying]]).sum())
        wrench = np.empty(6)
        total = 0.0
        for index in np.flatnonzero(carrying):
            mujoco.mj_contactForce(self.model, data, index, wrench)
            total += max(0.0, wrench[0])
        return total


def cube_spec():
    """Mount six hinges and twenty ball joints on a common free core."""
    spec = mujoco.MjSpec()
    spec.option.timestep = PHYSICS.sim_dt
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_EULER
    spec.option.solver = mujoco.mjtSolver.mjSOL_NEWTON
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 30.0
    spec.option.iterations = 50
    spec.option.tolerance = 1e-6
    core = spec.worldbody.add_body(name="core", pos=NOMINAL_RELEASE)
    core.add_freejoint(name="cube_free")
    spec.add_mesh(name="cubelet_mesh", file=str(ASSETS / "cubelet.obj"))
    core.add_geom(
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[0.008, 0, 0],
        mass=CUBE_MASS / 27,
        contype=0,
        conaffinity=0,
        group=3,
    )
    for name, cell in zip(CUBE_NAMES, CELLS):
        pos = cell * PITCH
        body = core.add_body(name=name, pos=pos)
        body.add_geom(
            name=name + "_shell",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname="cubelet_mesh",
            mass=CUBE_MASS / 27,
            rgba=[0.045, 0.045, 0.045, 1],
            condim=4,
            solref=CONTACT_REF,
            solimp=CONTACT_IMP,
            friction=[0.045, 0.00005, 0.00001],
        )
        center = np.count_nonzero(cell) == 1
        joint = body.add_joint(
            name=name,
            pos=-pos,
            type=mujoco.mjtJoint.mjJNT_HINGE if center else mujoco.mjtJoint.mjJNT_BALL,
            armature=2.0e-6,
        )
        if center:
            joint.axis = cell
        joint.damping = [6e-5, 0, 0] if np.ndim(joint.damping) else 6e-5
        for color in np.flatnonzero(NORMALS @ cell == 1):
            normal = NORMALS[color]
            size = np.full(3, 0.0076)
            size[np.flatnonzero(normal)] = 0.00002
            body.add_geom(
                name=f"{name}_sticker_{FACES[color]}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=normal * SIDE / 2,
                size=size,
                rgba=RGBA[color],
                contype=0,
                conaffinity=0,
                mass=0,
            )
    # A 0.14 mm contact margin engages across the nominal 0.12 mm spacing.
    # Apply the close fit only between puzzle shells. The same material applies
    # to every shell pairing, independently of the permutation.
    for first, second in combinations(CUBE_NAMES, 2):
        spec.add_pair(
            geomname1=first + "_shell",
            geomname2=second + "_shell",
            condim=4,
            margin=0.00014,
            solref=[0.006, 1.0],
            solimp=[0.92, 0.98, 0.00018, 0.5, 2.0],
            friction=[0.012, 0.012, 0.00005, 0.00001, 0.00001],
        )
    return spec


def hand_spec():
    """Load the vendored MJCF, dropping display meshes before compilation."""
    root = ET.parse(HAND_DIR / "right_hand.xml").getroot()
    for body in root.iter("body"):
        for visual in body.findall("geom[@class='plastic_visual']"):
            body.remove(visual)
    used = {g.get("mesh") for g in root.iter("geom")}
    for mesh in root.findall("asset/mesh"):
        if Path(mesh.attrib["file"]).stem not in used:
            root.find("asset").remove(mesh)
    root.find("compiler").set("meshdir", str((HAND_DIR / "assets").resolve()))
    for name in PAD_NAMES:
        pad = root.find(f".//body[@name='{name}']/geom[@class='plastic_collision']")
        pad.set("name", name + "_collision")
    return mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"))


def build_scene() -> Scene:
    spec = hand_spec()
    spec.modelname = "Shadow E3M5"
    # Undo the model's forearm-to-wrist yaw, then map palm -Y to world +Z.
    forearm = spec.body("rh_forearm")
    forearm.quat = [0.5, -0.5, -0.5, -0.5]
    forearm.pos = PALM_ORIGIN - [0, 0.24701, 0.010]
    for name in PAD_NAMES:
        pad = spec.geom(name + "_collision")
        pad.condim, pad.priority = 4, 1
        pad.solref, pad.solimp = CONTACT_REF, CONTACT_IMP
        pad.friction = [0.9, 0.005, 0.0001]
    hand = HandDescription(
        forearm.name,
        tuple(a.name for a in spec.actuators),
        tuple(j.name for j in spec.joints),
        PAD_NAMES,
        tuple((e.bodyname1, e.bodyname2) for e in spec.excludes),
        tuple(b.name for b in spec.bodies if b.name != "world"),
    )

    puzzle = cube_spec()
    spec.option = puzzle.option
    spec.worldbody.add_frame().attach_body(puzzle.body("core"), "puzzle_", "")
    spec.joint("puzzle_cube_free").name = "cube_free"
    spec.worldbody.add_geom(
        name="catch_plane",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[0.5, 0.5, 0.01],
        rgba=[0.22, 0.25, 0.28, 1],
    )
    spec.worldbody.add_light(pos=[0.15, -0.1, 0.55], dir=[-0.3, 0.3, -1])
    spec.stat.center, spec.stat.extent = [0, 0.10, 0.10], 0.38
    model = spec.compile()

    def ids(lookup, names):
        return np.array([lookup(n).id for n in names])

    joints = ids(model.joint, hand.joints)
    pads = ids(model.geom, (n + "_collision" for n in hand.pads))
    names = ["puzzle_" + name for name in CUBE_NAMES]
    bodies = ids(model.body, names)
    cube = ids(model.joint, names)
    stickers = {int(b): np.where(NORMALS @ c == 1, np.arange(6), -1) for b, c in zip(bodies, CELLS)}
    return Scene(
        model,
        hand,
        model.jnt_qposadr[joints],
        model.jnt_dofadr[joints],
        ids(model.actuator, hand.actuators),
        pads,
        model.geom_bodyid[pads],
        model.body("puzzle_core").id,
        int(model.jnt_qposadr[model.joint("cube_free").id]),
        bodies,
        ids(model.geom, (n + "_shell" for n in names)),
        model.jnt_qposadr[cube],
        model.jnt_dofadr[cube],
        np.flatnonzero(np.count_nonzero(CELLS, axis=1) == 1),
        stickers,
    )

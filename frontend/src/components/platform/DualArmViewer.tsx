// M2：双臂实时三维位姿。
//
// 一个 three.js 场景里放三份 SO-101（官方 URDF so101_new_calib）：
//   - 从臂：实体，按从臂实测关节角；
//   - 主臂：半透明，默认和从臂画在同一个位置（看主从误差），每段按它那个关节的主从误差着色；
//   - 目标：紫色半透明，从臂"正在去"的位置（M2 点动模式下是终点目标，其余模式是本帧下发目标）。
// 另外画从臂末端最近几秒的轨迹，和点动目标的末端位置。
// 关节角换算与 LeLab 原来的三维视图一致：度 → 弧度，夹爪 0–100 也按度换算（见 m2Api.ts）。
import React, { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import URDFLoader from "urdf-loader";
import type { URDFJoint, URDFLink, URDFRobot } from "urdf-loader";
import { loadMeshFile } from "@/lib/meshLoaders";
import { MOTORS, MOTOR_LABELS, type JointMap } from "@/lib/platformApi";
import {
  degToUrdf,
  errColor,
  m2Of,
  type TelemetryM2,
  type Vec3,
} from "@/lib/m2Api";
import { cn } from "@/lib/utils";

const URDF_PATH = "/so-101-urdf/urdf/so101_new_calib.urdf";
const TRAIL_LEN = 150; // 约 5 秒（30 Hz）
const SIDE_OFFSET = 0.42; // "并排"时主臂往右挪 42 cm
// 默认视角（three.js 坐标，Y 朝上）：从右前上方看，对准臂的中部
const VIEW_TARGET = new THREE.Vector3(0.15, 0.12, -0.02);
const VIEW_DIR = new THREE.Vector3(0.62, 0.5, 0.6).normalize();
const FIT_RADIUS = 0.36;

type Role = "follower" | "leader" | "target";

interface Layers {
  leader: boolean;
  target: boolean;
  trail: boolean;
  errColors: boolean;
  sideBySide: boolean;
}

const LAYER_LABELS: Record<keyof Layers, string> = {
  leader: "主臂",
  target: "目标",
  trail: "末端轨迹",
  errColors: "误差着色",
  sideBySide: "并排",
};

function materialFor(role: Role): THREE.Material {
  if (role === "follower")
    return new THREE.MeshStandardMaterial({
      color: 0xe8e2d6,
      roughness: 0.55,
      metalness: 0.05,
    });
  // 半透明的两份往远处偏一点（polygonOffset）：和从臂重合的部分被实体挡住，只露出"有偏差"的部分，
  // 也避免重合面闪烁（z-fighting）
  if (role === "leader")
    return new THREE.MeshStandardMaterial({
      color: 0x38bdf8,
      transparent: true,
      opacity: 0.45,
      depthWrite: false,
      roughness: 0.6,
      polygonOffset: true,
      polygonOffsetFactor: 2,
      polygonOffsetUnits: 2,
    });
  return new THREE.MeshBasicMaterial({
    color: 0xa855f7,
    transparent: true,
    opacity: 0.3,
    depthWrite: false,
    polygonOffset: true,
    polygonOffsetFactor: 4,
    polygonOffsetUnits: 4,
  });
}

function visualMeshes(link: URDFLink): THREE.Mesh[] {
  const meshes: THREE.Mesh[] = [];
  for (const child of link.children) {
    if ((child as unknown as { isURDFVisual?: boolean }).isURDFVisual) {
      child.traverse((o) => {
        if ((o as THREE.Mesh).isMesh) meshes.push(o as THREE.Mesh);
      });
    }
  }
  return meshes;
}

/** 关节 → 它带动的连杆上的网格（不含更下游的连杆）；键 "base" 是底座。 */
function meshesByJoint(robot: URDFRobot): Record<string, THREE.Mesh[]> {
  const out: Record<string, THREE.Mesh[]> = { base: visualMeshes(robot) };
  for (const name of MOTORS) {
    const joint = robot.joints[name] as URDFJoint | undefined;
    if (!joint) continue;
    const link = joint.children.find((c) => (c as URDFLink).isURDFLink) as
      | URDFLink
      | undefined;
    if (!link) continue;
    out[name] = visualMeshes(link);
  }
  return out;
}

function loadRobot(role: Role): Promise<URDFRobot> {
  return new Promise((resolve, reject) => {
    const manager = new THREE.LoadingManager();
    const loader = new URDFLoader(manager);
    loader.parseCollision = false;
    loader.packages = { so_arm_description: "/so-101-urdf" };
    loader.loadMeshCb = (path, mgr, done) => {
      const p = path.includes("/meshes/")
        ? `/so-101-urdf/meshes/${path.split("/meshes/").pop()}`
        : path;
      loadMeshFile(p, mgr, (obj, err) => done(obj as THREE.Object3D, err));
    };
    let robot: URDFRobot | null = null;
    manager.onLoad = () => {
      if (!robot) return;
      robot.userData.role = role;
      resolve(robot);
    };
    manager.onError = (url) =>
      console.warn("[DualArmViewer] 网格加载失败", url);
    loader.load(
      URDF_PATH,
      (r) => {
        robot = r;
      },
      undefined,
      (e) => reject(e),
    );
  });
}

/** 每个网格一份自己的材质（误差着色要逐段改颜色）。URDFLoader 在网格加载完后会把 URDF 里的
 *  共享材质套上去，时机不好卡，所以每次更新前检查一遍，被换掉了就换回来。 */
function ensureMaterials(robot: URDFRobot | undefined) {
  if (!robot) return;
  const role = robot.userData.role as Role;
  robot.traverse((o) => {
    const m = o as THREE.Mesh;
    if (!m.isMesh) return;
    if (!m.userData.own) {
      m.userData.own = materialFor(role);
      m.renderOrder = role === "follower" ? 0 : role === "leader" ? 2 : 1;
    }
    if (m.material !== m.userData.own) m.material = m.userData.own;
  });
}

function setJoints(robot: URDFRobot | null, q: JointMap | null | undefined) {
  if (!robot || !q) return;
  for (const m of MOTORS) {
    const v = q[m];
    if (v === undefined || v === null || !Number.isFinite(v)) continue;
    robot.setJointValue(m, degToUrdf(v));
  }
}

const fmtMm = (v: number | undefined) =>
  v === undefined ? "—" : (v * 1000).toFixed(0);

const DualArmViewer: React.FC<{
  telemetry: TelemetryM2 | null;
  running: boolean;
}> = ({ telemetry, running }) => {
  const containerRef = useRef<HTMLDivElement>(null);
  const [layers, setLayers] = useState<Layers>({
    leader: true,
    target: true,
    trail: true,
    errColors: true,
    sideBySide: false,
  });
  const [loaded, setLoaded] = useState(false);
  const fitRef = useRef<() => void>(() => {});
  const sideRef = useRef(false);
  const [loadError, setLoadError] = useState<string | null>(null);

  const sceneRef = useRef<{
    renderer: THREE.WebGLRenderer;
    scene: THREE.Scene;
    camera: THREE.PerspectiveCamera;
    controls: OrbitControls;
    world: THREE.Group;
    robots: Partial<Record<Role, URDFRobot>>;
    leaderMeshes: Record<string, THREE.Mesh[]>;
    targetMeshes: Record<string, THREE.Mesh[]>;
    trail: THREE.Line;
    trailPts: Vec3[];
    eeF: THREE.Mesh;
    eeL: THREE.Mesh;
    goal: THREE.Mesh;
    dirty: boolean;
  } | null>(null);

  // ---------------------------------------------------------------- 场景
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setClearColor(0x15151d);
    el.appendChild(renderer.domElement);
    renderer.domElement.style.display = "block";

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(40, 1, 0.01, 20);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = false;

    scene.add(new THREE.AmbientLight(0xffffff, 0.9));
    const key = new THREE.DirectionalLight(0xffffff, 1.4);
    key.position.set(1.5, 2.5, 1.2);
    scene.add(key);
    const fill = new THREE.DirectionalLight(0x99aaff, 0.5);
    fill.position.set(-1.5, 1, -1);
    scene.add(fill);
    const grid = new THREE.GridHelper(1.2, 24, 0x4b4b5a, 0x2c2c38);
    scene.add(grid);

    // URDF 是 Z 轴朝上，three.js 是 Y 轴朝上：整组绕 X 轴转 -90°
    const world = new THREE.Group();
    world.rotation.x = -Math.PI / 2;
    scene.add(world);
    // 基座坐标轴（红 X 前、绿 Y 左、蓝 Z 上），短一点免得挡视线
    const axes = new THREE.AxesHelper(0.06);
    world.add(axes);

    const trailGeom = new THREE.BufferGeometry();
    trailGeom.setAttribute(
      "position",
      new THREE.BufferAttribute(new Float32Array(TRAIL_LEN * 3), 3),
    );
    trailGeom.setDrawRange(0, 0);
    const trail = new THREE.Line(
      trailGeom,
      new THREE.LineBasicMaterial({ color: 0xfacc15 }),
    );
    trail.frustumCulled = false;
    world.add(trail);

    const sphere = (color: number, r: number, opacity = 1) =>
      new THREE.Mesh(
        new THREE.SphereGeometry(r, 16, 12),
        new THREE.MeshBasicMaterial({
          color,
          transparent: opacity < 1,
          opacity,
          depthTest: false,
        }),
      );
    const eeF = sphere(0xfacc15, 0.006);
    const eeL = sphere(0x60a5fa, 0.006, 0.8);
    const goal = sphere(0x22c55e, 0.009, 0.7);
    for (const s of [eeF, eeL, goal]) {
      s.renderOrder = 10;
      s.visible = false;
      world.add(s);
    }

    const s = {
      renderer,
      scene,
      camera,
      controls,
      world,
      robots: {},
      leaderMeshes: {},
      targetMeshes: {},
      trail,
      trailPts: [] as Vec3[],
      eeF,
      eeL,
      goal,
      dirty: true,
    };
    sceneRef.current = s;
    (window as unknown as { __dualArm?: unknown }).__dualArm = s; // 调试用：浏览器控制台里可以看场景

    // 视角：没动过鼠标之前，画布尺寸变了就重新"装下整条臂"（工作空间半径约 0.45 m）
    let userMoved = false;
    const fit = () => {
      const vfov = THREE.MathUtils.degToRad(camera.fov);
      const hfov = 2 * Math.atan(Math.tan(vfov / 2) * camera.aspect);
      const side = sideRef.current;
      // 并排时两条臂一起装进画面：视点挪到两臂中间，半径加大
      const center = VIEW_TARGET.clone();
      if (side) center.z += SIDE_OFFSET / 2; // URDF 的 -Y 在 three.js 里是 +Z
      const dist =
        (FIT_RADIUS + (side ? SIDE_OFFSET / 2 : 0)) /
        Math.sin(Math.min(vfov, hfov) / 2);
      controls.target.copy(center);
      camera.position.copy(center).addScaledVector(VIEW_DIR, dist);
      controls.update();
      s.dirty = true;
    };
    fitRef.current = () => {
      userMoved = false;
      fit();
    };
    const resize = () => {
      const w = el.clientWidth || 1;
      const h = el.clientHeight || 1;
      renderer.setSize(w, h, false);
      renderer.domElement.style.width = "100%";
      renderer.domElement.style.height = "100%";
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      if (!userMoved) fit();
      s.dirty = true;
    };
    renderer.domElement.addEventListener(
      "pointerdown",
      () => (userMoved = true),
    );
    renderer.domElement.addEventListener("wheel", () => (userMoved = true), {
      passive: true,
    });
    const ro = new ResizeObserver(resize);
    ro.observe(el);
    resize();
    controls.addEventListener("change", () => (s.dirty = true));

    let raf = 0;
    const loop = () => {
      raf = requestAnimationFrame(loop);
      if (!s.dirty) return;
      s.dirty = false;
      renderer.render(scene, camera);
    };
    loop();

    let cancelled = false;
    Promise.all([
      loadRobot("follower"),
      loadRobot("leader"),
      loadRobot("target"),
    ])
      .then(([f, l, t]) => {
        if (cancelled) return;
        s.robots = { follower: f, leader: l, target: t };
        s.leaderMeshes = meshesByJoint(l);
        s.targetMeshes = meshesByJoint(t);
        world.add(f, l, t);
        s.dirty = true;
        setLoaded(true);
      })
      .catch((e) => {
        console.error(e);
        setLoadError("三维模型加载失败（看浏览器控制台）");
      });

    return () => {
      cancelled = true;
      cancelAnimationFrame(raf);
      ro.disconnect();
      controls.dispose();
      renderer.dispose();
      el.removeChild(renderer.domElement);
      sceneRef.current = null;
    };
  }, []);

  // 切"并排"时重新取景
  useEffect(() => {
    sideRef.current = layers.sideBySide;
    fitRef.current();
  }, [layers.sideBySide]);

  // ---------------------------------------------------------------- 每帧遥测
  const m2 = m2Of(telemetry);
  const t = running ? telemetry : null;

  // 目标线框显示什么：点动从臂时显示终点目标；其余显示本帧下发目标
  const targetQ: JointMap | null = useMemo(() => {
    if (!t) return null;
    if (m2 && m2.arm === "follower" && m2.goal) return m2.goal;
    return t.target;
  }, [t, m2]);

  const jointErr: Record<string, number> | null = useMemo(() => {
    if (!t?.leader || !t.follower) return null;
    const e: Record<string, number> = {};
    for (const m of MOTORS)
      e[m] = Math.abs((t.leader[m] ?? 0) - (t.follower[m] ?? 0));
    return e;
  }, [t]);

  useEffect(() => {
    const s = sceneRef.current;
    if (!s || !loaded) return;
    const { follower, leader, target } = s.robots;
    ensureMaterials(follower);
    ensureMaterials(leader);
    ensureMaterials(target);
    setJoints(follower ?? null, t?.follower);
    setJoints(leader ?? null, t?.leader);
    setJoints(target ?? null, targetQ);
    if (leader) {
      leader.visible = layers.leader && !!t?.leader;
      leader.position.y = layers.sideBySide ? -SIDE_OFFSET : 0;
    }
    if (target) {
      target.visible = layers.target && !!targetQ;
    }
    // 半透明的两份只画"和从臂不重合"的连杆：一段连杆的位姿取决于它上游所有关节，
    // 上游关节都对齐（< 2°，舵机稳态误差约 1°）时这段和从臂完全重合，不画（重合面会闪烁，也没有信息）。底座永远重合。
    const showDiff = (
      meshes: Record<string, THREE.Mesh[]>,
      q: JointMap | null | undefined,
      offset: boolean,
    ) => {
      for (const mesh of meshes.base ?? []) mesh.visible = offset;
      let cum = 0;
      for (const m of MOTORS) {
        const d =
          q && t?.follower ? Math.abs((q[m] ?? 0) - (t.follower[m] ?? 0)) : 99;
        cum = Math.max(cum, d);
        for (const mesh of meshes[m] ?? []) mesh.visible = offset || cum >= 2;
      }
    };
    showDiff(s.leaderMeshes, t?.leader, layers.sideBySide);
    showDiff(s.targetMeshes, targetQ, false);
    // 主臂按关节误差着色
    for (const m of MOTORS) {
      const color =
        layers.errColors && jointErr ? errColor(jointErr[m]) : "#38bdf8";
      for (const mesh of s.leaderMeshes[m] ?? []) {
        (mesh.material as THREE.MeshStandardMaterial).color.set(color);
        // 对齐的部分淡一些，有偏差的部分更显眼
        (mesh.material as THREE.MeshStandardMaterial).opacity =
          layers.errColors && jointErr && jointErr[m] >= 3 ? 0.6 : 0.4;
      }
    }
    // 末端点、轨迹、点动目标
    const ef = t?.ee?.follower;
    const el = t?.ee?.leader;
    s.eeF.visible = !!ef;
    if (ef) s.eeF.position.set(ef[0], ef[1], ef[2]);
    s.eeL.visible = !!el && layers.leader;
    if (el)
      s.eeL.position.set(
        el[0],
        el[1] - (layers.sideBySide ? SIDE_OFFSET : 0),
        el[2],
      );
    const g = m2?.ee_goal;
    s.goal.visible = !!g;
    if (g) {
      const off = m2?.arm === "leader" && layers.sideBySide ? SIDE_OFFSET : 0;
      s.goal.position.set(g[0], g[1] - off, g[2]);
    }
    if (ef) {
      s.trailPts.push(ef);
      if (s.trailPts.length > TRAIL_LEN) s.trailPts.shift();
    } else if (!t) {
      s.trailPts.length = 0;
    }
    const attr = s.trail.geometry.getAttribute(
      "position",
    ) as THREE.BufferAttribute;
    s.trailPts.forEach((p, i) => attr.setXYZ(i, p[0], p[1], p[2]));
    attr.needsUpdate = true;
    s.trail.geometry.setDrawRange(0, s.trailPts.length);
    s.trail.visible = layers.trail;
    s.dirty = true;
  }, [t, targetQ, jointErr, layers, loaded, m2]);

  // ---------------------------------------------------------------- 叠加信息
  const ef = t?.ee?.follower;
  const el = t?.ee?.leader;
  const eeDist =
    ef && el ? Math.hypot(ef[0] - el[0], ef[1] - el[1], ef[2] - el[2]) : null;
  const worst = jointErr
    ? MOTORS.filter((m) => m !== "gripper").reduce(
        (a, m) => (jointErr[m] > a.v ? { m, v: jointErr[m] } : a),
        { m: "", v: 0 },
      )
    : null;

  return (
    <div className="w-full h-full relative" data-testid="dual-arm-viewer">
      <div ref={containerRef} className="absolute inset-0" />
      {!loaded && !loadError && (
        <div className="absolute inset-0 flex items-center justify-center text-gray-400 text-sm">
          加载三维模型…
        </div>
      )}
      {loadError && (
        <div className="absolute inset-0 flex items-center justify-center text-red-400 text-sm">
          {loadError}
        </div>
      )}

      {/* 左上：图例 */}
      <div className="absolute top-2 left-2 text-xs bg-black/65 rounded px-2 py-1.5 space-y-0.5 pointer-events-none">
        <div className="text-gray-200">
          <span className="inline-block w-3 h-3 rounded-sm bg-[#e8e2d6] align-middle mr-1" />
          从臂（实测）
        </div>
        <div className="text-gray-200">
          <span className="inline-block w-3 h-3 rounded-sm bg-sky-400/50 align-middle mr-1" />
          主臂（半透明{layers.errColors ? "，按主从误差着色" : ""}）
        </div>
        {layers.errColors && (
          <div className="text-gray-400 pl-4">
            <span className="text-sky-400">■</span> &lt;3°{" "}
            <span className="text-amber-400">■</span> 3–10°{" "}
            <span className="text-red-400">■</span> ≥10°
          </div>
        )}
        <div className="text-gray-200">
          <span className="inline-block w-3 h-3 rounded-sm bg-purple-500/50 align-middle mr-1" />
          {m2?.arm === "follower" ? "从臂终点目标" : "从臂下发目标"}
        </div>
        <div className="text-gray-200">
          <span className="text-yellow-300">●—</span> 从臂末端 / 轨迹
          {m2?.ee_goal && (
            <>
              {"  "}
              <span className="text-green-400">●</span> 点动目标
            </>
          )}
        </div>
      </div>

      {/* 右上：图层开关 */}
      <div className="absolute top-2 right-2 flex flex-wrap gap-1 justify-end max-w-[60%]">
        <button
          onClick={() => fitRef.current()}
          className="text-xs px-2 py-0.5 rounded border bg-black/50 border-gray-700 text-gray-300"
          title="视角回到默认（鼠标：左键转、右键平移、滚轮缩放）"
        >
          重置视角
        </button>
        {(Object.keys(LAYER_LABELS) as (keyof Layers)[]).map((k) => (
          <button
            key={k}
            onClick={() => setLayers((l) => ({ ...l, [k]: !l[k] }))}
            className={cn(
              "text-xs px-2 py-0.5 rounded border",
              layers[k]
                ? "bg-gray-700 border-gray-500 text-white"
                : "bg-black/50 border-gray-700 text-gray-500",
            )}
            data-testid={`layer-${k}`}
          >
            {LAYER_LABELS[k]}
          </button>
        ))}
      </div>

      {/* 下方：末端坐标与主从误差 */}
      {t && (
        <div className="absolute bottom-2 left-2 right-2 flex flex-wrap gap-x-4 gap-y-0.5 text-xs bg-black/65 rounded px-2 py-1 tabular-nums pointer-events-none">
          <span className="text-yellow-300">
            从臂末端 x{fmtMm(ef?.[0])} y{fmtMm(ef?.[1])} z{fmtMm(ef?.[2])} mm
          </span>
          {el && (
            <span className="text-sky-300">
              主臂末端 x{fmtMm(el[0])} y{fmtMm(el[1])} z{fmtMm(el[2])} mm
            </span>
          )}
          {eeDist !== null && (
            <span
              className={eeDist > 0.02 ? "text-amber-300" : "text-green-300"}
            >
              主从末端相距 {(eeDist * 1000).toFixed(0)} mm
            </span>
          )}
          {worst && worst.m && (
            <span
              style={{ color: errColor(worst.v) }}
              data-testid="worst-joint-err"
            >
              最大关节误差 {MOTOR_LABELS[worst.m]} {worst.v.toFixed(1)}°
            </span>
          )}
        </div>
      )}
      {!running && loaded && (
        <div className="absolute bottom-2 left-2 text-xs text-gray-500 bg-black/50 rounded px-2 py-1">
          未连接：连接后显示两条臂的实时位姿
        </div>
      )}
    </div>
  );
};

export default DualArmViewer;

// 新手"完整闭环"：从开箱到模型越用越好，一步一步该点哪里、做什么、做完是什么样。
// 首页的 WholeLoopGuide 和每个页面底部的 LoopNavigator 都读这一份；README 顶部也照它写。
// 改步骤时三处一起改。

export type LoopTrack = "real" | "sim";

export interface LoopStep {
  /** 稳定 id，也用在 data-testid 上。 */
  id: string;
  /** 显示的序号，从 1 开始。 */
  n: number;
  title: string;
  /** 步骤条上的一句话。 */
  short: string;
  /** "去这一步"跳到的页面；没有就是还不能点（例如开发中的环节）。 */
  route?: string;
  /** 这一步在哪儿点，按钮上的字。 */
  where: string;
  /** 接真臂时怎么做。 */
  real: string[];
  /** 模拟臂演练时怎么做（不接臂、不要模型和 GPU）。 */
  sim: string[];
  /** 做完的标志。 */
  done: string;
  /** 容易踩的坑。 */
  tips?: string[];
  /** 可选环节（步骤条上画成虚线）。 */
  optional?: boolean;
  /** 还在开发中。 */
  wip?: boolean;
}

export const LOOP_STEPS: LoopStep[] = [
  {
    id: "calibrate",
    n: 1,
    title: "标定两条臂",
    short: "让软件知道每个关节的零点和行程",
    route: "/calibration",
    where: "首页 Robot 卡片 → 配置（Calibrate）",
    real: [
      "首页左上 Robot 卡片：选一个机器人名字，没有就输入一个新名字创建。",
      "点配置，进入标定页：选主臂、从臂的串口，按页面提示把两条臂各标定一次。",
      "任务要看画面的话，同一页下面添加相机（名字记住，比如 front、wrist，训练和推理都要用同一个名字）。",
    ],
    sim: ["模拟臂不需要标定，直接跳到第 2 步。"],
    done: "首页 Robot 卡片显示 Ready（绿色）；控制台编辑档案时，标定下拉里能选到刚标的文件。",
    tips: [
      "标定只用做一次；换了舵机、拆过臂才要重标。",
      "旧环境的标定文件和 LeRobot 0.7 不通用，按 M0 约定用 _v07 结尾的新文件名。",
    ],
  },
  {
    id: "teleop",
    n: 2,
    title: "连接遥操作",
    short: "主臂一动从臂跟着动，三维模型和真臂一致",
    route: "/console",
    where: "首页右上「控制台」",
    real: [
      "① 档案选 real-so101 → 编辑：从下拉选两条臂的串口和第 1 步的标定 → 保存 → 连接。",
      "② 操作点「镜像遥操作」，慢慢拉主臂，看从臂和三维模型跟着动。",
      "③ 主从臂分别操控：用「只动从臂」试一遍各关节的行程，把一个安全姿态「存从臂当前位姿」，以后收尾点「回安全位」。",
    ],
    sim: [
      "档案选 sim-default → 连接 → 镜像遥操作。左下「模拟故障」里可以打开主臂自动摆动。",
      "试一下急停（Esc），再点「解除急停」，熟悉按钮。",
    ],
    done: "顶部状态灯是「镜像遥操作」；循环接近 30 Hz；三维里主臂没有红色的段（主从对齐）；关节方向和真臂一致。",
    tips: [
      "臂动的时候人在旁边，手边能断电。",
      "第 3 步录制用的是 LeLab 原来的录制功能，和控制台互斥：去录制前先在控制台点「断开」（会卸力，先扶住从臂）。",
    ],
  },
  {
    id: "record",
    n: 3,
    title: "采集示教数据",
    short: "用主臂带着从臂做任务，录成数据集",
    route: "/recording",
    where: "首页 Dataset 下拉 → 输入新名字 → Create new dataset…",
    real: [
      "首页 Dataset 下拉里输入新名字 → Create new dataset…：填任务描述、录几条、每条多长、复位时间。相机用第 1 步在标定页绑好的。",
      "开始录制：每一条从相同的起始姿态出发，用主臂带从臂完成一次任务；录完一条会自动进入复位时间，把物体摆回去。",
      "录完在首页 Dataset 里点开这个数据集（数据集浏览器）逐条检查。",
    ],
    sim: [
      "模拟臂录不了真示教。打开「接管续训」页，右侧「1. 原示教集」→「生成演示示教集」，几秒生成一份。",
    ],
    done: "数据集浏览器里能看到录好的每一条，画面和关节曲线对得上，没有黑屏和断帧。",
    tips: [
      "条数：常见做法是同一个任务录 50 条左右，物体位置要有变化。",
      "录坏的一条当场重录，不要留在数据集里。",
    ],
  },
  {
    id: "train",
    n: 4,
    title: "训练模型",
    short: "用示教数据训练一个策略（ACT / SmolVLA 等）",
    route: "/training",
    where: "首页「Create a model」→ Training",
    real: [
      "选第 3 步的数据集，选策略类型（4060 8 GB 上先用 ACT），填步数 → 开始训练。",
      "可以在本机训练，也可以交给 Hugging Face 云端（要先登录）。回首页，下面的任务列表能看进度和 loss。",
    ],
    sim: [
      "不用训练。第 5 步在推理中心直接点「用演示模型」（几 KB 的演示策略）。",
    ],
    done: "任务列表里这个任务完成，有检查点（推理中心 ① 模型里能扫描到它）。",
    tips: ["先用小步数（例如几千步）跑通整条链路，再加大步数。"],
  },
  {
    id: "sim-test",
    n: 0,
    title: "仿真试跑",
    short: "上真机前在 MuJoCo 仿真里跑一遍策略",
    route: "/inference-center",
    where: "首页右上「推理中心」→ 运行区选 mujoco-cube",
    real: [
      "推理中心运行区选 mujoco-cube → 连接：从臂换成 MuJoCo 物理仿真里的 SO-101，桌上有一个红色方块和一个绿色目标区。",
      "① 模型选第 4 步训出的检查点 → 开始推理，在仿真画面里确认动作方向、幅度正常，再上真机。",
      "想看模型在哪些位置能做对：首页右上「泛化热力图」，仿真里每一回合的方块位置和成败会自动画在桌面图上。",
    ],
    sim: [
      "控制台档案选 mujoco-cube → 连接 → 镜像遥操作，点「新回合（方块随机放）」换方块位置，「方块放进目标区」看成功判定。",
      "推理中心运行区选 mujoco-cube →「用演示模型」→ 开始推理，演示策略在仿真里跑。",
    ],
    done: "仿真画面里从臂按策略在动；MuJoCo 面板上的回合数、成功次数在更新。",
    tips: ["要装 mujoco（一键安装脚本已经装好；手动装：pip install mujoco）。不装的话其它功能照常，只有 mujoco-cube 连不上。"],
    optional: true,
  },
  {
    id: "infer",
    n: 5,
    title: "推理",
    short: "让模型自己做；选在哪跑（本机 / 云端）、怎么跑（同步 / RTC）",
    route: "/inference-center",
    where: "首页右上「推理中心」",
    real: [
      "运行区选 real-so101 →「连接机械臂」。",
      "① 模型：选第 4 步训出的检查点；④ 相机：名字和训练时一致。",
      "② 在哪跑：ACT 这类小模型选「本机」；π0.5 这类大模型选「云端 AutoDL」，按页面 ①②③ 依次测 SSH、启动服务、连隧道。",
      "③ 怎么跑：先用「RTC 实时分块」的「平滑优先」；想对比效果就换「异步不引导」再跑一次。",
      "「开始推理」，手放在急停上。",
    ],
    sim: [
      "运行区选 sim-default → 连接；① 模型 →「用演示模型」；② 本机；③ RTC 实时分块 → 开始推理。",
      "停止后换「异步不引导」再跑，对比「接缝记录」里的跳变。",
    ],
    done: "从臂按策略在做任务；RTC 可行域显示绿色；断粮次数是 0；接缝跳变 P95 很小（零点几度）。",
    tips: [
      "可行域变黄或红：推理太慢、块太短，页面上会写原因（例如延迟步数 d 超过块长的一半）。",
      "做得不好不要停在这里：第 6 步就是专门用来纠正它的。",
    ],
  },
  {
    id: "hil",
    n: 6,
    title: "接管纠正",
    short: "模型做错时暂停，人用主臂纠正，自动存成新数据",
    route: "/hil",
    where: "首页右上「接管续训」",
    real: [
      "① 连接 real-so101（主从臂都要）；② 模型沿用推理中心的设置；③ 录制默认「只录纠正段」→「开始接管会话」。",
      "看到做错了 → 按空格暂停：从臂停住，主臂自动转到从臂的姿态，提示「已对齐」。",
      "按 Tab 开始纠正：主臂卸力，手扶主臂把动作做对；再按 Tab 结束，这一段存成一条数据。",
      "按空格继续让模型自己做。重复几次后点「结束会话」。",
    ],
    sim: [
      "② 模型选「用『有缺陷』的演示模型（腕俯仰偏 12°）」→ 开始接管会话。",
      "看到腕部偏了按空格，对齐后按 Tab，用 ④ 模拟人手把腕部扳回 −12°，再按 Tab，空格继续。",
    ],
    done: "「已存条数」每纠正一次加 1；时间线上出现红色的纠正段，点开能看这一段的关节曲线。",
    tips: [
      "没显示「已对齐」时不能开始纠正，这是为了接管时从臂不跳。",
      "纠正短于 0.5 s 当误触，不存。",
    ],
  },
  {
    id: "finetune",
    n: 7,
    title: "合并微调",
    short: "原示教 + 接管数据合在一起，在原模型上继续训练",
    route: "/hil",
    where: "「接管续训」页右侧 2. 合并 → 3. 微调",
    real: [
      "「1. 原示教集」选第 3 步的数据集（第一次要选一次）。",
      "「2. 合并」：默认勾了原示教集和到这一轮为止所有接管数据 → 合并。",
      "「3. 微调」：ACT 先试 2000 步、batch 8 → 开始微调，看 loss 曲线。",
    ],
    sim: ["合并 → 微调步数填 150 → 开始微调，几十秒跑完。"],
    done: "合并完成并显示条数和纠正帧数；微调完成，loss 曲线是往下走的。",
    tips: ["合并要求相机名、分辨率、fps 一致；不一致时页面会列出哪里不一样。"],
  },
  {
    id: "deploy",
    n: 8,
    title: "部署再跑一轮",
    short: "换上新模型回到第 6 步，接管越来越少",
    route: "/hil",
    where: "「接管续训」页右侧 4. 部署",
    real: [
      "「4. 部署」把微调好的模型设为当前模型。",
      "回到左边再「开始接管会话」，跑第 2 轮，回到第 6 步。",
    ],
    sim: ["部署 → 再开始接管会话。第 2 轮腕部不再偏，基本不用接管。"],
    done: "版本关系图多了一轮；每轮的干预频率图里，每分钟接管次数下降、平均干预间隔变长。一直循环到几乎不用接管。",
  },
];

/** 主线步骤（不含可选环节），给"第 n / 8 步"用。 */
export const MAIN_STEPS = LOOP_STEPS.filter((s) => !s.optional);

/** 闭环回到哪一步。 */
export const LOOP_BACK_TO = "hil";

/** 页面 → 它属于闭环的哪几步（第一个是主要的）。首页不算。 */
const ROUTE_STEPS: [prefix: string, ids: string[]][] = [
  ["/calibration", ["calibrate"]],
  ["/console", ["teleop"]],
  ["/teleoperation", ["teleop"]],
  ["/recording", ["record"]],
  ["/edit-dataset", ["record"]],
  ["/upload", ["record"]],
  ["/training", ["train"]],
  ["/inference-center", ["infer"]],
  ["/inference", ["infer"]],
  ["/hil", ["hil", "finetune", "deploy"]],
  ["/genmap", ["sim-test"]],
];

export function stepsForPath(pathname: string): LoopStep[] {
  for (const [prefix, ids] of ROUTE_STEPS) {
    if (pathname === prefix || pathname.startsWith(prefix + "/")) {
      return ids.map((id) => LOOP_STEPS.find((s) => s.id === id)!);
    }
  }
  return [];
}

export function nextMainStep(id: string): LoopStep | null {
  if (id === "deploy") return MAIN_STEPS.find((s) => s.id === LOOP_BACK_TO) ?? null;
  const i = MAIN_STEPS.findIndex((s) => s.id === id);
  return i >= 0 && i + 1 < MAIN_STEPS.length ? MAIN_STEPS[i + 1] : null;
}

export function prevMainStep(id: string): LoopStep | null {
  const i = MAIN_STEPS.findIndex((s) => s.id === id);
  return i > 0 ? MAIN_STEPS[i - 1] : null;
}

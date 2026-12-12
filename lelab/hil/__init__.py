"""M4 接管续训闭环：策略推理时暂停 → 主臂对齐到从臂 → 人接管录纠正示教（标记 intervention）
→ 合并进原示教集 → 从当前模型微调 → 部署新模型 → 再跑一轮。

- mode.py      控制进程里的 "hil" 模式（DAgger 三阶段状态机 + 录制 + 时间线）
- recorder.py  后台写 LeRobotDataset（带 intervention 列）
- store.py     设置、会话记录、闭环（轮次 / 版本关系）的 JSON 存取
- pipeline.py  合并、微调（LeLab 训练任务）、部署、每轮统计、模拟臂演示数据
- commands.py  等价的 LeRobot 命令
- api.py       /hil/* 接口
"""

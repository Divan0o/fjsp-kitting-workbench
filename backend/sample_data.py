# -*- coding: utf-8 -*-
"""
Standard benchmark-inspired multi-material BOM kitting FJSP instance
(MK01-style flexible routing + shared material batches + due dates & weights)
and 5 thesis perturbation presets.
"""
from copy import deepcopy

BASE_INSTANCE = {
    "name": "MK01-Kit-6x5 (多物料齐套共享批次算例)",
    "machines": ["M1", "M2", "M3", "M4", "M5"],
    "materials": {
        "R1": {
            "name": "主壳体铸件",
            "unit": "件",
            "shared": True,
            "batches": [
                {"batch_id": 0, "arrival": 0, "qty": 6},
                {"batch_id": 1, "arrival": 14, "qty": 8},
                {"batch_id": 2, "arrival": 28, "qty": 8},
            ],
        },
        "R2": {
            "name": "精密主轴组件",
            "unit": "套",
            "shared": True,
            "batches": [
                {"batch_id": 0, "arrival": 0, "qty": 4},
                {"batch_id": 1, "arrival": 18, "qty": 6},
                {"batch_id": 2, "arrival": 32, "qty": 6},
            ],
        },
        "R3": {
            "name": "伺服控制模块",
            "unit": "套",
            "shared": True,
            "batches": [
                {"batch_id": 0, "arrival": 0, "qty": 5},
                {"batch_id": 1, "arrival": 16, "qty": 6},
                {"batch_id": 2, "arrival": 30, "qty": 6},
            ],
        },
        "R4": {
            "name": "专用密封套件",
            "unit": "套",
            "shared": False,
            "batches": [
                {"batch_id": 0, "arrival": 0, "qty": 6},
                {"batch_id": 1, "arrival": 20, "qty": 8},
            ],
        },
    },
    "jobs": [
        {
            "job_id": "J1",
            "name": "标准阀体订单",
            "due_date": 28,
            "weight": 1,
            "urgent": False,
            "operations": [
                {"op_id": 1, "name": "粗加工", "machines": {"M1": 6, "M2": 8}, "bom": {"R1": 3, "R4": 2}},
                {"op_id": 2, "name": "精铣", "machines": {"M2": 7, "M3": 5}, "bom": {}},
                {"op_id": 3, "name": "部装", "machines": {"M4": 6, "M5": 7}, "bom": {"R2": 2}},
            ],
        },
        {
            "job_id": "J2",
            "name": "重点急单-伺服箱",
            "due_date": 20,
            "weight": 3,
            "urgent": True,
            "operations": [
                {"op_id": 1, "name": "壳体加工", "machines": {"M1": 5, "M3": 7}, "bom": {"R1": 3, "R2": 2}},
                {"op_id": 2, "name": "电控装配", "machines": {"M3": 6, "M4": 5}, "bom": {"R3": 3}},
                {"op_id": 3, "name": "联调测试", "machines": {"M5": 6, "M4": 8}, "bom": {}},
            ],
        },
        {
            "job_id": "J3",
            "name": "常规泵体订单",
            "due_date": 32,
            "weight": 1,
            "urgent": False,
            "operations": [
                {"op_id": 1, "name": "车削", "machines": {"M2": 6, "M1": 7}, "bom": {"R1": 3}},
                {"op_id": 2, "name": "钻孔", "machines": {"M3": 6, "M4": 7}, "bom": {"R4": 2}},
                {"op_id": 3, "name": "总装", "machines": {"M5": 5, "M2": 7}, "bom": {"R2": 2, "R3": 2}},
            ],
        },
        {
            "job_id": "J4",
            "name": "外贸齿轮箱",
            "due_date": 40,
            "weight": 1,
            "urgent": False,
            "operations": [
                {"op_id": 1, "name": "箱体铣削", "machines": {"M1": 7, "M2": 6}, "bom": {"R1": 3, "R4": 2}},
                {"op_id": 2, "name": "主轴装配", "machines": {"M3": 5, "M4": 6}, "bom": {"R2": 2}},
                {"op_id": 3, "name": "终检包装", "machines": {"M5": 5, "M4": 6}, "bom": {}},
            ],
        },
        {
            "job_id": "J5",
            "name": "VIP急单-执行器",
            "due_date": 24,
            "weight": 3,
            "urgent": True,
            "operations": [
                {"op_id": 1, "name": "底座加工", "machines": {"M2": 5, "M3": 6}, "bom": {"R1": 2, "R3": 2}},
                {"op_id": 2, "name": "精密合装", "machines": {"M4": 6, "M5": 5}, "bom": {"R2": 2}},
                {"op_id": 3, "name": "老化测试", "machines": {"M5": 4, "M1": 6}, "bom": {}},
            ],
        },
        {
            "job_id": "J6",
            "name": "备品备件批次",
            "due_date": 44,
            "weight": 1,
            "urgent": False,
            "operations": [
                {"op_id": 1, "name": "精车", "machines": {"M1": 5, "M2": 6}, "bom": {"R4": 2}},
                {"op_id": 2, "name": "模块装配", "machines": {"M3": 7, "M4": 6}, "bom": {"R3": 2}},
                {"op_id": 3, "name": "出厂检验", "machines": {"M5": 5, "M3": 6}, "bom": {}},
            ],
        },
    ],
    "machine_unavailable": [],  # list of {"cid": ..., "machine": "M2", "start": 10, "end": 18}
    "hard_deadlines": [],       # list of {"cid": ..., "job_id": "J2", "deadline": 24}
    "kitting_priorities": [],   # list of {"cid": ..., "job_id": "J2", "op_id": 1, "material_id": "R2", "batch_id": 0}
    "assignment_rules": [],     # list of {"cid": ..., "job_id": ..., "op_id": ..., "machine": ..., "mode": "FORCE"|"FORBID"}
    "objective": {
        "mode": "WEIGHTED_SUM",  # WEIGHTED_SUM | EPSILON_CONSTRAINT
        "alpha": 1,
        "beta": 2,
        "makespan_ub": None,
    },
}


SCENARIO_PRESETS = [
    {
        "id": "S1",
        "tag": "共享抢料",
        "title": "急单 J5 优先锁现货 + J2 交期提前",
        "text": "急单 J5 工序2优先使用 R2 现货批次0，急单 J2 交期提前到 24 且权重提高到 4。",
    },
    {
        "id": "S2",
        "tag": "物料延误",
        "title": "R2 第1批晚到至时刻 26 触发齐套阻塞",
        "text": "物料 R2 第1批到货延误到 26，整体完工时间放宽上限设为 55 并优先压低加权总拖期。",
    },
    {
        "id": "S3",
        "tag": "冲突定位",
        "title": "物理无解：R1 第1批晚到 + J1 硬交期撞车",
        "text": "物料 R1 第1批延误到 30，并且要求 J1 必须在 25 前硬交期完工，同时 J2 工序1优先锁 R1 现货批次0，J3 工序1优先锁 R1 现货批次0。",
    },
    {
        "id": "S4",
        "tag": "设备检修",
        "title": "M3 设备 12–22 故障检修 + 急单插单 J7",
        "text": "设备 M3 在 12 到 22 期间故障检修不可用，同时插入急单 J7，交期 32，权重 3，工序1需 R1 2件、R3 2套。",
    },
    {
        "id": "S5",
        "tag": "缺料守恒",
        "title": "第2层守恒预检：R2 减量导致总供给不足",
        "text": "物料 R2 第1批供应量削减到 1，第2批供应量削减到 1。",
    },
    {
        "id": "S6",
        "tag": "自纠错",
        "title": "翻译错自纠：J5 工序号写错 → L2 拦截 → 自动修正为工序2",
        "text": "急单 J5 工序1优先锁 R2 现货批次0，J1 工序2 指定 M3。",
    },
]


def get_base_instance():
    return deepcopy(BASE_INSTANCE)

# 立轴混流式 Francis + 真开边界（待做，代码未动）

状态（2026-12-04）：用户选择**立轴混流式 Francis**，要求入流在入口**生成新粒子**、
出流在出口**删除老粒子**，不建上下游拓展水库。开边界实现方式已选定
**B：粒子总数可变（free list / active 掩码 / 输出压缩）**。用户正在算水泵，
明确“代码先不动，算完水泵再改代码”。本文件只是设计清单，未改任何源码。

## 1. 机型与流向

- 立轴混流式 Francis：轴 **z（竖直）**，轮盘 **x–y 水平**；
- 蜗壳/导叶径向进水 → 转轮（径向向内 + 轴向向下）→ 尾水管 → 出口；
- 重力 **−z**，与轴线同向；转轮 free rotor，绕 z；
- 与水轮机 v3 的横轴 Pelton 完全不同，几何/流态/开边界都要重做。

## 2. 开边界（已选 B：粒子总数可变）

- 入口：蜗壳进口截面；按定流速注入（定水头方案更复杂，待定）；
- 出口：尾水管出口；粒子越过出口平面即删除；
- 不建 upstream/downstream reservoir；粒子总数随注入/删除变化。

实现 B 的核心：

- **容量预分配**：`fluid_cap` = 峰值流体粒子数（按入口流量/域体积估），
  流体区 `[0, fluid_cap)` 固定，固体/壁面区从 `fluid_cap` 开始，偏移不随
  active 数变化；
- **active 掩码 / free list**：每个流体槽位有 active 标志；删除的槽位进 free list，
  入口注入时从 free list 取槽位；`ntotal_active` 是当前活跃数；
- **邻域搜索/所有流体 kernel**：只遍历 active 槽位（用 active 掩码或 active
  索引列表），cell list/cell hist 不能把 inactive 槽位算进去；
- **输出压缩**：每帧把 active 流体 + 固体 + 壁面压实写出，`num`/`ntotal` 随帧变化；
  viewer 已能处理每帧 n 不同的情况（`applyFrame` 会重建 cloud），但要实测；
- **质量平衡**：注入率由目标流量（入口面积 × 流速）或“出口删除数反馈”决定；
  需要监控 active 数/水位，避免抽干或灌满；
- **checkpoint**：若以后要续算，必须存 active 掩码/free list/`ntotal_active`；
  free rotor 目前本来就不支持 checkpoint，先不做。

## 3. 求解器改动（等水泵算完再做，按 B）

- **数组/布局**：deck 的流体区扩到 `fluid_cap`；固体/壁面偏移改用 `fluid_cap`，
  不随 active 数变化；多出的流体槽位初始 inactive（位置放远/标记）；
- **active 掩码 + free list**：host/device 各一份；`ntotal_active` 是当前活跃数；
  删除的槽位进 free list，注入时取用；
- **所有流体 kernel 必须 active-aware**：pass1/pass2/constitution/update/cell hist/
  neighbor list/reductions/输出；这是改动量最大、最容易漏的地方；inactive 槽位
  不能进 cell list，否则会污染邻居搜索；
- **入口注入**：每步或每 N 步从 free list 取槽位，设置 x,y,z,v,rho；
  x,y 用低差异序列/哈希在入口截面内分布；`vz=-U`（可选 swirl）；
  `rho=rho0`、`rhoc=0`、`drhodt=0`、`dvxdt=0`、`viscos=0`、`SForce=0`；
- **出口删除**：`z < z_out` 的 active 粒子置 inactive，槽位进 free list；
- **输出压缩**：每帧把 active 流体 + 固体 + 壁面压实写出，`num`/`ntotal` 随帧变化；
  viewer 的 `applyFrame` 已能在 n 变化时重建 cloud，但必须实测；
- **环境变量**：`SPH_INLET_Z`、`SPH_OUTLET_Z`、`SPH_INLET_R`、`SPH_INLET_VZ`、
  `SPH_INLET_SWIRL`、`SPH_FLUID_CAP`、`SPH_INJECT_RATE`；
- **限制**：单卡（与 `SPH_ROTOR` 一致）；free rotor 不支持 checkpoint；若以后
  要 checkpoint，必须存 active 掩码/free list/`ntotal_active`。

## 4. 几何（简化 3D）

- 方管/圆柱域，蜗壳用**环形通道近似**；入口在侧面；
- 8–12 片固定导叶；12–17 片转轮叶片（crown/band 之间），轴 z；
- 尾水管：扩散段；出口在下端；
- 叶片加厚/闭合/倒圆，避免 v3 的薄斗壳缺口和高压离群粒子；
- 初步 0.01 m 间距，域约 0.5×0.5×0.9 m，约 30 万粒子；先跑 2–3 s。

## 5. 风险 / 待定

- **B 的改动面**：所有流体 kernel/邻域/输出都要 active-aware；漏一个就会把
  inactive 槽位算进密度/邻居，表现为局部爆炸；性能也有开销；
- **质量平衡**：active 数随注入/删除变化；入口注入率要用目标流量或出口删除数
  反馈控制，否则会抽干/灌满；
- **输出/viewer**：每帧 n 变化，viewer 会重建 cloud；帧多时重建开销大，需实测；
- **checkpoint**：B 需要存 active 掩码/free list/`ntotal_active`；free rotor 本来
  就不支持，先不做；
- 薄叶片/体素缺口 → 高压离群粒子（v3 已见）；必须 seal/闭合、加压力上限或硬边界；
- 自由转轮 z 轴：I 从 deck 算，μ 轴承摩擦；
- 入口边界：定流速最简单；定水头需要压力边界，复杂；
- 3D 解析度/粒子数：先粗后细。

## 6. 下一步

1. 等水泵算完；
2. 先做 **B 的最小验证**：直管 + 入口注入/出口删除，无转轮；验证 active 数、
   质量平衡、输出压缩、viewer 每帧 n 变化；
3. 再做简化 Francis（环形蜗壳近似、导叶、转轮、尾水管）短算例；
4. 最后接自由转轮、出片。

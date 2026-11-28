# 面向小众物种少样本识别的特征分布校准原型网络

基于 CUB-200-2011 的完整课程项目：Java 17 + DJL/PyTorch 后端，Vue 3 + Element Plus + ECharts 前端。支持真实 base 训练、base 统计量、四组少样本评测、HTTP 图片推理、训练曲线和二维 PCA 特征可视化。

## 已实现功能

- CUB-200：base 120 类、val 30 类、test 50 类，图像统一为 RGB / 84×84 / CHW / ImageNet 归一化。
- 5-way、1-shot、200 Episodes；四组方法为 `baseline`、`calibrate`、`calibrate_align`、`adaptive`。
- SimpleConv / ResNet12 特征网络、base 分类训练、均值方差校准、可微分布对齐正则、高置信自适应原型。
- 正式模型与统计量、逐 query / 逐物种结果、前端 summary JSON。
- JDK 内置 HTTP 服务：真实 Episode、CUB 图片、四方法预测、训练曲线和特征文件。
- Vue 页面：实验看板、真实图片 Demo、训练曲线、校准前后特征散点；Mock 仅用于前端独立预览。

## 环境

- JDK 17+（本机验证使用 JDK 21）
- Maven 3.9+
- Node.js 22+、npm 10+
- CUB 数据根目录：`data/CUB_200_2011/CUB_200_2011/`
- 数据划分：`data/splits/cub200/`

Windows PowerShell 如提示禁止运行 `npm.ps1`，使用 `npm.cmd`，不要关闭系统执行策略。

## 一键联调

在项目根目录打开两个终端。

后端（默认端口 8080）：

```powershell
mvn compile exec:java "-Dexec.mainClass=fdcp.app.Cub200Experiment" "-Dexec.args=serve"
```

前端：

```powershell
cd web
npm.cmd ci
npm.cmd run dev
```

访问 `http://localhost:5173/`。开发服务器把 `/api` 代理到 `http://localhost:8080`，生产构建读取 `web/.env.production`。

如果 8080 被占用，例如改用 18080：

```powershell
mvn compile exec:java "-Dexec.mainClass=fdcp.app.Cub200Experiment" "-Dexec.args=serve --port 18080"
```

```powershell
cd web
$env:VITE_API_BASE_URL="http://localhost:18080"
npm.cmd run dev
```

前端独立 Mock 预览：

```powershell
cd web
$env:VITE_API_BASE_URL="mock"
npm.cmd run dev
```

## 正式训练与实验

以下命令均在项目根目录运行。已有模型不会因误操作被覆盖；确需替换时必须显式加 `--force`，建议优先使用新目录。

### 1. 普通 base 模型（5 轮真实曲线展示）

```powershell
mvn compile exec:java "-Dexec.mainClass=fdcp.app.Cub200Experiment" "-Dexec.args=train --model-dir checkpoints/simpleconv-base-e5-seed42-curves --backbone simpleconv --dim 64 --epochs 5 --batch-size 32 --learning-rate 0.1 --seed 42"
mvn compile exec:java "-Dexec.mainClass=fdcp.app.Cub200Experiment" "-Dexec.args=stats --model-dir checkpoints/simpleconv-base-e5-seed42-curves --stats-file cache/base-stats-simpleconv-e5-seed42-curves.json"
```

### 2. 分布对齐模型（5 轮真实曲线展示）

```powershell
mvn compile exec:java "-Dexec.mainClass=fdcp.app.Cub200Experiment" "-Dexec.args=train --model-dir checkpoints/simpleconv-base-align-e5-seed42-curves --backbone simpleconv --dim 64 --epochs 5 --batch-size 32 --learning-rate 0.1 --seed 42 --align-lambda 0.1"
mvn compile exec:java "-Dexec.mainClass=fdcp.app.Cub200Experiment" "-Dexec.args=stats --model-dir checkpoints/simpleconv-base-align-e5-seed42-curves --stats-file cache/base-stats-simpleconv-align-e5-seed42-curves.json"
```

每次训练自动保存 `training-curve.json`，字段为 `method / epoch / trainLoss / trainAccuracy`。5 轮模型只用于真实曲线展示；正式 e30 结果继续使用既有 `simpleconv-base-e30` 与 `simpleconv-base-align-e30`，不得把两种训练轮数混为一次实验。完整复现可将 `--epochs 5` 改为 `--epochs 30` 并使用新目录。普通模型不得用于 `calibrate_align`，对齐模型也不得用于其余三组。

### 3. 200 Episodes 正式评测

普通模型一次运行三组：

```powershell
mvn compile exec:java "-Dexec.mainClass=fdcp.app.Cub200Experiment" "-Dexec.args=eval --model-dir checkpoints/simpleconv-base-e30 --stats-file cache/base-stats-simpleconv-e30.json --configs configs/baseline.json,configs/calibrate.json,configs/adaptive.json --episodes 200 --seed 43 --output results/raw/formal-e30-seed43"
```

对齐模型单独运行：

```powershell
mvn compile exec:java "-Dexec.mainClass=fdcp.app.Cub200Experiment" "-Dexec.args=eval --model-dir checkpoints/simpleconv-base-align-e30 --stats-file cache/base-stats-simpleconv-align-e30.json --configs configs/calibrate_align.json --episodes 200 --seed 43 --output results/raw/formal-e30-seed43-align"
```

`--seed` 改变 Episode 采样种子；`--episodes` 覆盖配置中的 Episode 数。seed=42 的正式结果位于 `results/raw/formal-e30-seed42/`，不要使用旧目录中未对齐训练的 `calibrate_align` 历史结果。

### 4. 真实特征与看板数据

普通模型导出三组：

```powershell
mvn compile exec:java "-Dexec.mainClass=fdcp.app.Cub200Experiment" "-Dexec.args=features --model-dir checkpoints/simpleconv-base-e30 --stats-file cache/base-stats-simpleconv-e30.json --configs configs/baseline.json,configs/calibrate.json,configs/adaptive.json --output-dir results/raw"
```

对齐模型导出 `calibrate_align`：

```powershell
mvn compile exec:java "-Dexec.mainClass=fdcp.app.Cub200Experiment" "-Dexec.args=features --model-dir checkpoints/simpleconv-base-align-e30 --stats-file cache/base-stats-simpleconv-align-e30.json --configs configs/calibrate_align.json --output-dir results/raw"
```

合并正式 summary 与真实训练曲线（Python 3，仅使用标准库）：

```powershell
python scripts/collect_results.py
```

输出：`results/raw/summary.json`、`results/raw/curves.json` 和 `results/raw/features/*.json`。

## HTTP 接口

- `GET /api/health`
- `POST /api/demo/random-episode`
- `POST /api/demo/predict`
- `GET /api/demo/image?index=...`
- `GET /api/results/summary`
- `GET /api/results/curves`
- `GET /api/results/features?method=calibrate&stage=after`

Episode 内部标签始终为 `0..N-1`；响应另带全局物种 ID 和名称，不能把全局 ID 直接传给原型分类器。

## 最终验证

```powershell
mvn test
cd web
npm.cmd ci
npm.cmd run build
```

## 实验结果解释边界

seed=42 的 200 Episodes 结果为：baseline 35.50%±3.11%，calibrate 33.40%±3.02%，adaptive 33.40%±3.02%，calibrate_align 33.20%±2.87%。seed=43 的结果为：baseline 29.50%±2.86%，calibrate 30.60%±2.89%，adaptive 30.60%±2.89%，calibrate_align 35.50%±2.96%。这些数字是当前 SimpleConv / 1-shot 设置下的实测值，不表示校准或自适应必然提高准确率。

当前校准后 D_shift 上升，且 adaptive 与 calibrate 数值一致；报告应如实讨论高置信门控、统计量估计和校准强度，不得写成“校准一定降低偏移”或“自适应一定提升准确率”。

## 目录

- `src/main/java/fdcp/data`：CUB、划分、Episode、公共 Batch 契约
- `src/main/java/fdcp/model`：CNN、base 训练、模型 IO、训练曲线
- `src/main/java/fdcp/calibrate`：均值方差校准、base 统计量、PCA 导出
- `src/main/java/fdcp/proto`：原型、损失、自适应更新、baseline
- `src/main/java/fdcp/app`：训练 / 统计 / 评测 / 特征 / 服务 CLI
- `src/main/java/fdcp/api`：真实 HTTP 服务与 JSON 响应
- `web/`：Vue 前端
- `contracts/`：公共接口与 API 契约
- `results/raw/`：真实实验结果，不以 `mocks/` 作为实验数据

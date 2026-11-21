# 面向小样本分类的特征分布校准原型网络

本科课程实验骨架，使用 Java 17、Maven 和 DJL。

## 当前状态

本仓库当前只包含公共接口、数据契约、待实现类和 mock JSON。除明确标注为已实现的方法外，`UnsupportedOperationException` 表示对应成员需要完成的代码，不代表功能已经实现。

## 五人模块

| 分支 | 模块 | 主要目录 |
|---|---|---|
| `feature/data-eval` | 数据、采样、评测、结果导出 | `fdcp.data`、`fdcp.eval` |
| `feature/model-training` | CNN、训练、模型服务 | `fdcp.model` |
| `feature/calibration` | 特征校准、分布统计、流程集成 | `fdcp.calibrate`、`fdcp.app`、`fdcp.api` |
| `feature/prototype-loss` | 原型、损失、自适应、Baseline | `fdcp.proto` |
| `feature/web-ui` | 专职前端 | `web/` |

## 构建与运行

本机需要 JDK 17+ 和 Maven 3.9+。也可以直接用 IntelliJ IDEA 打开 `pom.xml`，由 IDEA 下载 Maven 依赖。

```bash
mvn compile
mvn test
mvn exec:java
```

DJL 的 PyTorch 本地运行库、模型训练和数据集接入将在后续实现中确认；当前骨架不声称已经完成真实训练或推理。

## 开工前必读

- `contracts/interfaces.md`：Java 接口、数组形状和资源管理约定。
- `contracts/api.md`：前后端 HTTP 与 JSON 字段。
- `mocks/`：前端独立开发使用的模拟数据。
- `data/README.md`：数据集放置和划分要求。

公共接口变更必须先由全组确认，不能在个人分支中直接修改契约。

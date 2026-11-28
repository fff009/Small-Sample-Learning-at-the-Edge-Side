# 前后端 API 契约

真实服务默认监听 `http://localhost:8080`，Vite 开发服务器将 `/api` 代理到该地址。所有实验接口读取真实模型或真实结果文件；`mocks/` 仅在前端 `VITE_API_BASE_URL=mock` 时使用。

## GET `/api/health`

```json
{"status":"UP","mock":false}
```

## POST `/api/demo/random-episode`

请求：

```json
{"nWay":5,"kShot":1,"qQuery":1,"seed":42}
```

响应：

```json
{
  "mock":false,
  "supportIds":["/api/demo/image?index=123"],
  "queryIds":["/api/demo/image?index=456"],
  "supportLabels":[0],
  "queryLabels":[0],
  "supportGlobalLabels":[151],
  "queryGlobalLabels":[151]
}
```

`supportIds/queryIds` 是真实图片 URL，不再使用彩色占位 ID。局部标签供 Episode 分类使用，全局 ID 仅用于映射物种名称。

## GET `/api/demo/image?index=123`

返回数据集中的原始 JPEG 图片；`index` 是 test split 内样本下标，不是全局物种 ID。

## POST `/api/demo/predict`

请求字段：`nWay`、`kShot`、`qQuery`、`seed`、`calibrationEnabled`、`alignLambda`、`adaptiveEnabled`、`alpha`、`tau`、`nIter`。服务按相同 seed 重建 Episode。

响应：

```json
{
  "mock":false,
  "predictedClass":2,
  "predictedGlobalId":153,
  "predictedSpeciesName":"species name",
  "trueClass":2,
  "trueGlobalId":153,
  "trueSpeciesName":"species name",
  "probabilities":[0.03,0.08,0.71,0.11,0.07],
  "distances":[4.21,3.77,1.02,3.15,3.92],
  "candidates":[{"globalId":151,"speciesName":"species A","probability":0.03,"distance":4.21}],
  "latencyMs":38.5,
  "queryIndex":0,
  "queryCount":5,
  "calibrationEnabled":true,
  "adaptiveEnabled":false,
  "alignedModel":false,
  "transductive":false
}
```

当前页面展示第一条 query 的候选概率和距离，`queryCount` 表示本次 Episode 实际预测的 query 总数。

## GET `/api/results/summary`

返回 `{"mock":false,"results":[]}`。每项包含：`method`、`shot`、`seed`、`episodes`、`accuracyMean`、`accuracyCi95`、`shiftBefore`、`shiftAfter`。

## GET `/api/results/curves`

返回 `{"curves":[]}`。每项包含 `method`、`epoch`、`trainLoss`、`trainAccuracy`，数据来自训练命令自动写出的 `training-curve.json`。

## GET `/api/results/features?method=calibrate&stage=after`

`method` 为四组方法之一，`stage` 只允许 `before` 或 `after`。返回离线确定性二维 PCA 结果：`method`、`stage`、`points`。每个点包含 `x`、`y`、`kind`、`label`；`kind` 只允许 `support`、`query`、`prototype`。

## 错误响应

参数错误返回 HTTP 400，服务内部错误返回 HTTP 500：

```json
{"error":"INVALID_ARGUMENT","message":"nWay must be positive"}
```

真实实验结果和 mock 结果必须使用不同数据源，禁止将 mock 数字写入报告。

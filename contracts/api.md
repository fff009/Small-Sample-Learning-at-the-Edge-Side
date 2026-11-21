# 前后端 API 契约

当前只冻结字段，不代表接口已经实现。真实服务由成员 3 在后端集成阶段提供，前端先读取 `mocks/`。

## POST `/api/demo/random-episode`

请求：

```json
{"nWay":5,"kShot":1,"qQuery":1,"seed":42}
```

响应包含 support/query 图片标识、episode 内标签及预测结果。图片传输方式在实现前另行确认，不在骨架阶段写死。

## POST `/api/demo/predict`

请求字段：`nWay`、`kShot`、`qQuery`、`seed`、`calibrationEnabled`、`alignLambda`、`adaptiveEnabled`、`alpha`、`tau`、`nIter`。

响应：

```json
{
  "predictedClass":2,
  "trueClass":2,
  "probabilities":[0.03,0.08,0.71,0.11,0.07],
  "distances":[4.21,3.77,1.02,3.15,3.92],
  "latencyMs":38.5,
  "calibrationEnabled":true,
  "adaptiveEnabled":false,
  "transductive":false
}
```

## GET `/api/results/summary`

返回实验数组，每项包含：`method`、`shot`、`seed`、`episodes`、`accuracyMean`、`accuracyCi95`、`shiftBefore`、`shiftAfter`。

## GET `/api/results/curves`

返回训练曲线：`method`、`epoch`、`trainLoss`、`trainAccuracy`。

## GET `/api/results/features`

返回离线降维结果：`method`、`stage`、`points`。每个点包含 `x`、`y`、`kind`、`label`；`kind` 只允许 `support`、`query`、`prototype`。

## 错误响应

```json
{"error":"INVALID_ARGUMENT","message":"nWay must be positive"}
```

真实实验结果和 mock 结果必须使用不同数据源，禁止将 mock 数字写入报告。

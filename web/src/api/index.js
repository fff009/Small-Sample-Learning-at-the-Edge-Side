/**
 * API 层 — 唯一对接文件
 * 
 * 字段契约严格按 contracts/api.md 冻结，禁止自行修改字段名/类型/含义。
 * 真实接口对接时，只需要改 .env.production 里的 VITE_API_BASE_URL。
 *
 * 关键：Vite 把 JSON 转成 named exports，没有 default export，
 * 所以必须用 `import * as xxx from 'xxx.json'`。
 * 用错了会拿到空对象，图表全空！
 */
import axios from 'axios'
import * as summaryJson from '../../../mocks/summary.json'
import * as curvesJson from '../../../mocks/curves.json'
import * as predictJson from '../../../mocks/predict.json'
import * as featuresJson from '../../../mocks/features.json'

// 'mock' = 读队友 mocks/*.json，不需要后端
// 真实地址（如 'http://localhost:8080'）= 请求后端
const BASE = import.meta.env.VITE_API_BASE_URL
const USE_MOCK = BASE === 'mock'

export const isMock = USE_MOCK

export function resolveApiUrl(path) {
  if (!path || /^https?:\/\//.test(path)) return path
  return `${USE_MOCK ? '' : (BASE || '')}${path}`
}

const http = axios.create({ baseURL: USE_MOCK ? '' : BASE })

http.interceptors.response.use(
  r => r,
  err => Promise.reject(err)
)

/** POST /api/demo/random-episode — 小样本分类演示生成 Episode
 * 契约：contracts/api.md 第 5-13 行
 * 请求：{ nWay, kShot, qQuery, seed }
 * 响应：{ supportIds[], queryIds[], supportLabels[], queryLabels[] }
 */
export async function randomEpisode(payload) {
  if (USE_MOCK) {
    await new Promise(r => setTimeout(r, 200))
    return {
      supportIds: Array.from({ length: payload.nWay * payload.kShot }, (_, i) => `s_${i}`),
      queryIds: Array.from({ length: payload.nWay * payload.qQuery }, (_, i) => `q_${i}`),
      supportLabels: Array.from({ length: payload.nWay * payload.kShot }, (_, i) => i % payload.nWay),
      queryLabels: Array.from({ length: payload.nWay * payload.qQuery }, (_, i) => i % payload.nWay),
      mock: true
    }
  }
  return http.post('/api/demo/random-episode', payload).then(r => r.data)
}

/** POST /api/demo/predict — 执行预测
 * 契约：contracts/api.md 第 15-32 行
 * 响应：{ predictedClass, trueClass, probabilities[], distances[], latencyMs, calibrationEnabled, adaptiveEnabled, transductive }
 */
export async function predict(payload) {
  if (USE_MOCK) {
    await new Promise(r => setTimeout(r, 350))
    return { ...predictJson }
  }
  return http.post('/api/demo/predict', payload).then(r => r.data)
}

/** GET /api/results/summary — 实验结果汇总表
 * 契约：contracts/api.md 第 34-36 行
 * 响应：{ results[]: { method, shot, seed, episodes, accuracyMean, accuracyCi95, shiftBefore, shiftAfter } }
 * accuracyMean / accuracyCi95 是小数（0.50 = 50%）
 */
export async function fetchSummary() {
  if (USE_MOCK) {
    await new Promise(r => setTimeout(r, 100))
    return summaryJson
  }
  return http.get('/api/results/summary').then(r => r.data)
}

/** GET /api/results/curves — 训练曲线
 * 契约：contracts/api.md 第 38-40 行
 * 响应：{ curves[]: { method, epoch, trainLoss, trainAccuracy } }
 */
export async function fetchCurves() {
  if (USE_MOCK) {
    await new Promise(r => setTimeout(r, 100))
    return curvesJson
  }
  return http.get('/api/results/curves').then(r => r.data)
}

/** GET /api/results/features — 特征降维散点
 * 契约：contracts/api.md 第 42-44 行
 * 请求参数：method, stage
 * 响应：{ method, stage, points[]: { x, y, kind, label } }
 * kind 只允许 'support' | 'query' | 'prototype'
 */
export async function fetchFeatures(params) {
  if (USE_MOCK) {
    await new Promise(r => setTimeout(r, 150))
    return { ...featuresJson, method: params.method, stage: params.stage }
  }
  return http.get('/api/results/features', { params }).then(r => r.data)
}

<template>
  <div class="page">
    <div class="page-head">
      <div>
        <div class="page-title">CUB-200 少样本识别演示</div>
        <div class="page-subtitle">同一 seed 重建 Episode，support/query 使用局部标签，全局 ID 仅用于物种名称。</div>
      </div>
      <el-tag :type="isMock ? 'warning' : 'success'" effect="dark">
        {{ isMock ? 'Mock 数据' : '真实模型推理' }}
      </el-tag>
    </div>

    <el-alert v-if="error" :title="error" type="error" show-icon :closable="false" class="alert" />

    <div class="workspace">
      <div class="card config-card">
        <div class="card-title">实验配置</div>
        <el-form label-position="top">
          <el-form-item label="方法">
            <el-radio-group v-model="method" class="method-group">
              <el-radio-button value="baseline">baseline</el-radio-button>
              <el-radio-button value="calibrate">calibrate</el-radio-button>
              <el-radio-button value="calibrate_align">align</el-radio-button>
              <el-radio-button value="adaptive">adaptive</el-radio-button>
            </el-radio-group>
          </el-form-item>
          <div class="form-grid">
            <el-form-item label="N-way">
              <el-input-number v-model="form.nWay" :min="2" :max="10" controls-position="right" />
            </el-form-item>
            <el-form-item label="K-shot">
              <el-input-number v-model="form.kShot" :min="1" :max="5" controls-position="right" />
            </el-form-item>
            <el-form-item label="Seed">
              <el-input-number v-model="form.seed" :min="0" :max="999999" controls-position="right" />
            </el-form-item>
          </div>
          <el-button type="primary" :loading="loadingEpisode" class="wide" @click="generate">
            生成 Episode
          </el-button>
          <el-button type="success" :loading="loadingPredict" class="wide predict-button"
                     :disabled="loadingEpisode" @click="runPrediction">
            执行预测
          </el-button>
        </el-form>
        <el-divider />
        <div class="config-detail">
          <span>qQuery = 1</span>
          <span v-if="method === 'calibrate' || method === 'adaptive'">alpha = 0.7</span>
          <span v-if="method === 'calibrate_align'">alignLambda = 0.1</span>
          <span v-if="method === 'adaptive'">nIter = 3 / tau = 0.9</span>
        </div>
      </div>

      <div class="card episode-card">
        <div class="card-head"><div class="card-title">CUB 图片</div><span v-if="episode">seed = {{ form.seed }}</span></div>
        <el-empty v-if="!episode" description="请先生成一个 Episode" :image-size="80" />
        <template v-else>
          <h4>Support 参考图片</h4>
          <div class="image-grid">
            <div v-for="(url, index) in episode.supportIds" :key="`s-${index}`" class="image-item">
              <img v-if="!isMock" :src="resolveApiUrl(url)" alt="support bird" />
              <div v-else class="mock-image">{{ episode.supportLabels[index] + 1 }}</div>
              <span>类别 {{ episode.supportLabels[index] + 1 }}</span>
              <small>{{ supportSpecies(index) }}</small>
            </div>
          </div>
          <el-divider />
          <h4>Query 待识别图片</h4>
          <div class="query-wrap">
            <img v-if="!isMock" :src="resolveApiUrl(episode.queryIds[0])" alt="query bird" />
            <div v-else class="mock-image query">?</div>
            <div>
              <b>{{ prediction ? prediction.trueSpeciesName || `真实类别 ${prediction.trueClass + 1}` : '尚未预测' }}</b>
              <p v-if="prediction" :class="prediction.predictedClass === prediction.trueClass ? 'correct' : 'wrong'">
                {{ prediction.predictedClass === prediction.trueClass ? '预测正确' : '预测错误' }}：
                {{ prediction.predictedSpeciesName || `类别 ${prediction.predictedClass + 1}` }}
              </p>
            </div>
          </div>
        </template>
      </div>
    </div>

    <div class="card result-card" v-if="prediction">
      <div class="card-head">
        <div class="card-title">预测结果</div>
        <span>{{ Number(prediction.latencyMs).toFixed(2) }} ms · {{ prediction.queryCount || 1 }} 条 query</span>
      </div>
      <div class="metrics">
        <div><span>预测局部类别</span><b>{{ prediction.predictedClass + 1 }}</b></div>
        <div><span>真实局部类别</span><b>{{ prediction.trueClass + 1 }}</b></div>
        <div><span>校准</span><b>{{ prediction.calibrationEnabled ? '开启' : '关闭' }}</b></div>
        <div><span>自适应</span><b>{{ prediction.adaptiveEnabled ? '开启' : '关闭' }}</b></div>
      </div>
      <el-table v-if="prediction.candidates" :data="prediction.candidates" size="small">
        <el-table-column prop="speciesName" label="候选物种" min-width="180" />
        <el-table-column label="局部类别" width="100">
          <template #default="scope">{{ prediction.candidates.indexOf(scope.row) + 1 }}</template>
        </el-table-column>
        <el-table-column label="概率" width="150">
          <template #default="scope">{{ formatProbability(scope.row.probability) }}</template>
        </el-table-column>
        <el-table-column label="原型距离（越短越相似）" min-width="260">
          <template #default="scope">
            <el-progress
              :percentage="distancePercentage(scope.row.distance)"
              :stroke-width="14"
              :color="scope.row.globalId === prediction.predictedGlobalId ? '#67c23a' : '#409eff'"
              :format="() => Number(scope.row.distance).toFixed(2)"
            />
          </template>
        </el-table-column>
      </el-table>
      <div class="probability-note">极小概率使用科学计数法；距离条越短，表示 query 与该类别原型越相似。</div>
    </div>
  </div>
</template>

<script setup>
import { reactive, ref } from 'vue'
import { isMock, predict, randomEpisode, resolveApiUrl } from '@/api'

const method = ref('baseline')
const form = reactive({ nWay: 5, kShot: 1, qQuery: 1, seed: 42 })
const episode = ref(null)
const prediction = ref(null)
const loadingEpisode = ref(false)
const loadingPredict = ref(false)
const error = ref('')

function payload() {
  return {
    nWay: form.nWay,
    kShot: form.kShot,
    qQuery: 1,
    seed: form.seed,
    calibrationEnabled: method.value !== 'baseline',
    alpha: 0.7,
    alignLambda: method.value === 'calibrate_align' ? 0.1 : 0,
    tau: 0.9,
    nIter: method.value === 'adaptive' ? 3 : 0,
    adaptiveEnabled: method.value === 'adaptive'
  }
}

async function generate() {
  loadingEpisode.value = true
  error.value = ''
  prediction.value = null
  try {
    episode.value = await randomEpisode(payload())
  } catch (e) {
    episode.value = null
    error.value = e.response?.data?.message || e.message
  } finally {
    loadingEpisode.value = false
  }
}

async function runPrediction() {
  await generate()
  if (!episode.value) return
  loadingPredict.value = true
  error.value = ''
  try {
    prediction.value = await predict(payload())
  } catch (e) {
    error.value = e.response?.data?.message || e.message
  } finally {
    loadingPredict.value = false
  }
}

function supportSpecies(index) {
  if (!prediction.value?.candidates || !episode.value.supportGlobalLabels) {
    return `局部类别 ${episode.value.supportLabels[index] + 1}`
  }
  const globalId = episode.value.supportGlobalLabels[index]
  return prediction.value.candidates.find(c => c.globalId === globalId)?.speciesName || `物种 ${globalId}`
}

function formatProbability(value) {
  const probability = Number(value)
  if (!Number.isFinite(probability)) return '-'
  if (probability > 0 && probability < 0.001) return probability.toExponential(3)
  return `${(probability * 100).toFixed(2)}%`
}

function distancePercentage(value) {
  const distances = prediction.value?.candidates?.map(c => Number(c.distance)) || []
  const maximum = Math.max(...distances)
  return maximum > 0 ? Math.max(2, (Number(value) / maximum) * 100) : 100
}
</script>

<style scoped>
.page { padding: 4px; }
.page-head, .card-head { display: flex; justify-content: space-between; align-items: center; gap: 16px; }
.card-head > span { color: var(--el-text-color-secondary); font-size: 13px; }
.alert { margin-top: 18px; }
.workspace { display: grid; grid-template-columns: 340px 1fr; gap: 20px; margin-top: 20px; }
.config-card { align-self: start; }
.method-group { display: grid; grid-template-columns: 1fr 1fr; width: 100%; gap: 8px; }
.method-group :deep(.el-radio-button__inner) { width: 100%; border: 1px solid var(--el-border-color); border-radius: 6px !important; box-shadow: none; }
.form-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
.form-grid .el-form-item:last-child { grid-column: 1 / -1; }
.form-grid :deep(.el-input-number) { width: 100%; }
.wide { width: 100%; margin: 0; }
.predict-button { margin-top: 10px; }
.config-detail { display: flex; flex-direction: column; gap: 8px; color: var(--el-text-color-secondary); font-size: 12px; }
.episode-card h4 { margin: 18px 0 14px; }
.image-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(110px, 1fr)); gap: 14px; }
.image-item { display: flex; flex-direction: column; align-items: center; gap: 5px; text-align: center; }
.image-item img, .mock-image { width: 100%; aspect-ratio: 1; object-fit: cover; border-radius: 10px; background: #e8eef7; border: 1px solid var(--el-border-color); }
.image-item small { color: var(--el-text-color-secondary); min-height: 28px; }
.mock-image { display: grid; place-items: center; font-size: 32px; color: #4776b9; }
.query-wrap { display: flex; align-items: center; gap: 22px; }
.query-wrap img, .query-wrap .mock-image { width: 150px; height: 150px; object-fit: cover; border-radius: 12px; }
.query-wrap p { margin-bottom: 0; }
.correct { color: #67c23a; }
.wrong { color: #f56c6c; }
.result-card { margin-top: 20px; }
.metrics { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 18px 0; }
.metrics div { background: rgba(255,255,255,.04); padding: 14px; border-radius: 8px; display: flex; flex-direction: column; gap: 6px; }
.metrics span { color: var(--el-text-color-secondary); font-size: 12px; }
.probability-note { margin-top: 12px; color: var(--el-text-color-secondary); font-size: 12px; }
@media (max-width: 900px) { .workspace { grid-template-columns: 1fr; } .metrics { grid-template-columns: 1fr 1fr; } }
</style>

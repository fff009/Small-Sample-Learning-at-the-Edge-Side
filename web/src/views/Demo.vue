<template>
  <div class="demo-page">
    <div class="page-title">小样本分类演示</div>
    <div class="page-subtitle">调整参数 → 生成 episode → 执行原型网络预测</div>

    <div class="card">
      <div class="card-title">实验参数</div>
      <div class="param-grid">
        <div v-for="item in baseParams" :key="item.key">
          <div class="param-label">{{ item.label }}</div>
          <el-input-number
            v-model="params[item.key]"
            :min="item.min"
            :max="item.max"
            :step="item.step || 1"
            :precision="item.precision || 0"
            controls-position="right"
            style="width:100%"
          />
        </div>
      </div>

      <div class="param-grid" style="margin-top: 16px; padding-top: 16px; border-top: 1px solid var(--el-border-color);">
        <div v-for="item in switches" :key="item.key">
          <div class="param-label">{{ item.label }}</div>
          <el-switch
            v-model="params[item.key]"
            :active-text="'开启'"
            :inactive-text="'关闭'"
            :active-color="item.color || '#409EFF'"
            inactive-color="#4a4a6a"
          />
        </div>
        <div v-for="item in numParams" :key="item.key">
          <div class="param-label">{{ item.label }}</div>
          <el-input-number
            v-model="params[item.key]"
            :min="item.min"
            :max="item.max"
            :step="item.step || 1"
            :precision="item.precision || 0"
            controls-position="right"
            style="width:100%"
          />
        </div>
      </div>

      <div style="display:flex; gap:12px; margin-top: 22px; flex-wrap: wrap;">
        <el-button class="gradient-btn" size="large" :loading="genLoading" @click="doGenerate">
          生成 Episode
        </el-button>
        <el-button class="gradient-btn" size="large" :loading="predLoading" :disabled="!episodeGenerated" @click="doPredict">
          执行预测
        </el-button>
        <el-button class="ghost-btn" size="large" @click="resetParams">重置</el-button>
      </div>
    </div>

    <div class="grid-2">
      <div class="card">
        <div class="card-title">Support 集 ({{ params.nWay }}×{{ params.kShot }})</div>
        <div
          class="placeholder-grid"
          :style="{ gridTemplateColumns: 'repeat(' + params.nWay + ', 1fr)' }"
        >
          <div
            v-for="(cell, i) in supportCells"
            :key="'s'+i"
            class="placeholder-cell"
            :style="{ background: cell.bg }"
          >
            <span class="label-badge">L{{ cell.label }}</span>
            <span class="cell-emoji">{{ cell.emoji }}</span>
          </div>
        </div>
      </div>

      <div class="card">
        <div class="card-title">Query 集 ({{ params.nWay }}×{{ params.qQuery }})</div>
        <div
          class="placeholder-grid"
          :style="{ gridTemplateColumns: 'repeat(' + params.nWay + ', 1fr)' }"
        >
          <div
            v-for="(cell, i) in queryCells"
            :key="'q'+i"
            class="placeholder-cell"
            :style="{ background: cell.bg }"
          >
            <span class="label-badge">L{{ cell.label }}</span>
            <span class="cell-emoji">{{ cell.emoji }}</span>
          </div>
        </div>
      </div>
    </div>

    <div class="card" v-if="result">
      <div class="card-title">预测结果</div>
      <div class="grid-3">
        <div>
          <div class="sub-label">预测类别</div>
          <div class="result-highlight">
            第 {{ result.predictedClass }} 类
            <el-tag
              v-if="result.predictedClass === result.trueClass"
              type="success" effect="dark" size="small" style="margin-left:8px"
            >✓ 正确</el-tag>
            <el-tag v-else type="danger" effect="dark" size="small" style="margin-left:8px">
              ✗ 错误 (真 {{ result.trueClass }})
            </el-tag>
          </div>
          <div class="sub-label" style="margin-top:14px">
            <span class="latency-badge">⏱ {{ result.latencyMs }} ms</span>
          </div>
        </div>

        <div>
          <div class="sub-label">类别概率</div>
          <div v-for="(p, i) in result.probabilities" :key="i" class="prob-item">
            <span class="prob-label">L{{ i }}</span>
            <div class="prob-bar-wrap">
              <div
                class="prob-bar"
                :class="{ correct: i === result.predictedClass }"
                :style="{ width: (p*100).toFixed(0) + '%' }"
              ></div>
            </div>
            <span class="prob-val">{{ (p*100).toFixed(1) }}%</span>
          </div>
        </div>

        <div>
          <div class="sub-label">距离原型</div>
          <el-table :data="distancesRows" size="small" style="width:100%" :border="false">
            <el-table-column prop="cls" label="类别" width="70" />
            <el-table-column prop="dist" label="距离 (↓)" />
            <el-table-column label="最小" width="60">
              <template #default="{ row }">
                <span v-if="row.isMin" class="min-check">✓</span>
              </template>
            </el-table-column>
          </el-table>
          <div class="state-tags">
            <el-tag :type="result.calibrationEnabled?'success':'info'" size="small">
              校准 {{ result.calibrationEnabled?'ON':'OFF' }}
            </el-tag>
            <el-tag :type="result.adaptiveEnabled?'success':'info'" size="small" style="margin-left:6px">
              自适应 {{ result.adaptiveEnabled?'ON':'OFF' }}
            </el-tag>
            <el-tag v-if="result.transductive" type="warning" size="small" style="margin-left:6px">
              转导
            </el-tag>
          </div>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, computed } from 'vue'
import { ElMessage } from 'element-plus'
import { randomEpisode, predict } from '@/api'

const params = ref({
  nWay: 5, kShot: 1, qQuery: 1, seed: 42,
  calibrationEnabled: true, alignLambda: 0, adaptiveEnabled: false, nIter: 0
})

const baseParams = [
  { key: 'nWay', label: 'nWay (类别数)', min: 2, max: 20 },
  { key: 'kShot', label: 'kShot (每类 support)', min: 1, max: 10 },
  { key: 'qQuery', label: 'qQuery (每类 query)', min: 1, max: 10 },
  { key: 'seed', label: 'seed', min: 1, max: 9999 }
]

const switches = [
  { key: 'calibrationEnabled', label: '校准开关', color: '#409EFF' },
  { key: 'adaptiveEnabled', label: '自适应开关', color: '#67C23A' }
]

const numParams = [
  { key: 'alignLambda', label: 'alignLambda (对齐)', min: 0, step: 0.1, precision: 2 },
  { key: 'nIter', label: 'nIter (迭代次数)', min: 0, max: 20 }
]

const colorPalette = [
  ['#FF6B6B', '#ff9a9a'], ['#4ECDC4', '#7eeee6'], ['#FFE66D', '#fff2a8'],
  ['#95E1D3', '#c6f0e5'], ['#A8E6CF', '#cff3e5'], ['#DDA0DD', '#eac2ea'],
  ['#87CEEB', '#b8e0f0'], ['#FFB347', '#ffcf85']
]
const emojis = ['🐱', '🐶', '🐦', '🐸', '🐟', '🦋', '🐝', '🦊']

const supportCells = computed(() => {
  const arr = []
  for (let k = 0; k < params.value.kShot; k++)
    for (let n = 0; n < params.value.nWay; n++)
      arr.push({
        label: n,
        bg: `linear-gradient(135deg, ${colorPalette[n][0]}, ${colorPalette[n][1]})`,
        emoji: emojis[n % emojis.length]
      })
  return arr
})
const queryCells = computed(() => {
  const arr = []
  for (let q = 0; q < params.value.qQuery; q++)
    for (let n = 0; n < params.value.nWay; n++)
      arr.push({
        label: n,
        bg: `linear-gradient(135deg, ${colorPalette[n][1]}, ${colorPalette[n][0]})`,
        emoji: emojis[n % emojis.length]
      })
  return arr
})

const episodeGenerated = ref(false)
const result = ref(null)
const genLoading = ref(false)
const predLoading = ref(false)

async function doGenerate() {
  genLoading.value = true
  try {
    await randomEpisode({
      nWay: params.value.nWay,
      kShot: params.value.kShot,
      qQuery: params.value.qQuery,
      seed: params.value.seed
    })
    episodeGenerated.value = true
    result.value = null
    ElMessage.success('Episode 已生成')
  } catch (e) {
    ElMessage.error('生成失败：' + (e.message || e))
  } finally {
    genLoading.value = false
  }
}

async function doPredict() {
  predLoading.value = true
  try {
    result.value = await predict({ ...params.value })
    ElMessage.success('预测完成')
  } catch (e) {
    ElMessage.error('预测失败：' + (e.message || e))
  } finally {
    predLoading.value = false
  }
}

function resetParams() {
  params.value = {
    nWay: 5, kShot: 1, qQuery: 1, seed: 42,
    calibrationEnabled: true, alignLambda: 0, adaptiveEnabled: false, nIter: 0
  }
  episodeGenerated.value = false
  result.value = null
}

const distancesRows = computed(() => {
  if (!result.value) return []
  const d = result.value.distances
  const min = Math.min(...d)
  return d.map((v, i) => ({ cls: i, dist: v, isMin: v === min }))
})
</script>

<style scoped>
.demo-page { padding: 4px; }
.param-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
  gap: 16px;
}
.param-label {
  font-size: 12px;
  color: var(--el-text-color-secondary);
  margin-bottom: 6px;
}

.placeholder-grid {
  display: grid;
  gap: 10px;
  margin-top: 12px;
}
.placeholder-cell {
  width: 100%;
  aspect-ratio: 1;
  border-radius: 10px;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  color: #fff;
  font-size: 12px;
  font-weight: 600;
  box-shadow: 0 3px 10px rgba(0, 0, 0, 0.3);
  position: relative;
  overflow: hidden;
}
.placeholder-cell::after {
  content: '';
  position: absolute;
  inset: 0;
  background: linear-gradient(135deg, rgba(255, 255, 255, 0.15), transparent 50%);
  pointer-events: none;
}
.label-badge {
  position: absolute;
  top: 6px; left: 6px;
  background: rgba(0, 0, 0, 0.5);
  padding: 2px 6px;
  border-radius: 4px;
  font-size: 11px;
}
.cell-emoji { font-size: 22px; opacity: 0.9; }

.sub-label { font-size: 13px; color: var(--el-text-color-secondary); margin-bottom: 8px; }
.result-highlight {
  font-size: 28px;
  font-weight: 700;
  background: linear-gradient(90deg, #67C23A, #95d475);
  -webkit-background-clip: text;
  background-clip: text;
  -webkit-text-fill-color: transparent;
}
.latency-badge {
  background: linear-gradient(135deg, #E6A23C, #f0c78a);
  padding: 4px 12px;
  border-radius: 20px;
  font-size: 13px;
  font-weight: 600;
  color: #1a1a2e;
}

.prob-item { display: flex; align-items: center; gap: 12px; margin-bottom: 10px; }
.prob-label { width: 70px; font-weight: 600; color: var(--el-text-color-regular); }
.prob-bar-wrap {
  flex: 1; height: 22px;
  background: rgba(255, 255, 255, 0.05);
  border-radius: 11px;
  overflow: hidden;
  position: relative;
}
.prob-bar {
  height: 100%;
  background: linear-gradient(90deg, #409EFF, #66b1ff);
  border-radius: 11px;
  transition: width 0.6s cubic-bezier(0.2, 0.8, 0.2, 1);
}
.prob-bar.correct { background: linear-gradient(90deg, #67C23A, #95d475); }
.prob-val { width: 60px; text-align: right; font-family: monospace; font-weight: 600; }
.min-check { color: #67C23A; font-weight: 700; }
.state-tags { margin-top: 14px; font-size: 12px; color: var(--el-text-color-secondary); }
</style>

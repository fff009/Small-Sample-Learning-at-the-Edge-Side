<template>
  <div class="features-page">
    <div class="page-title">特征可视化</div>
    <div class="page-subtitle">校准前后特征空间分布 (t-SNE/PCA 降维结果)</div>

    <div class="card">
      <div class="card-title">控制面板</div>
      <div class="ctrl-row">
        <div>
          <div class="ctrl-label">Method</div>
          <el-select v-model="method" style="width:200px">
            <el-option label="baseline" value="baseline" />
            <el-option label="calibrate" value="calibrate" />
            <el-option label="calibrate_align" value="calibrate_align" />
            <el-option label="adaptive" value="adaptive" />
          </el-select>
        </div>
        <div>
          <div class="ctrl-label">Stage</div>
          <el-select v-model="stage" style="width:200px">
            <el-option label="校准前 (before)" value="before" />
            <el-option label="校准后 (after)" value="after" />
          </el-select>
        </div>
        <el-button class="gradient-btn" :loading="loading" @click="doRefresh">刷新视图</el-button>
      </div>
    </div>

    <div class="card">
      <div class="card-title main-title">
        2D 特征空间 — {{ method }} / {{ stage }}
        <span class="kind-legend">
          <span><i class="dot c"></i> support</span>
          <span><i class="dot s"></i> query</span>
          <span><i class="dot d"></i> prototype</span>
        </span>
      </div>
      <div ref="scatterRef" class="scatter"></div>
    </div>

    <div class="card" style="padding: 16px 22px;">
      <div class="legend-note">
        <strong>图例说明：</strong> 颜色映射不同类别 (label 0..N-1)，形状映射点类型 (kind)。
        {{ isMock ? '当前展示 mock。' : '当前为真实 Episode；before/after 分别拟合 PCA，仅比较相对聚集，不直接比较坐标数值。' }}
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, nextTick, onMounted, onBeforeUnmount } from 'vue'
import { ElMessage } from 'element-plus'
import * as echarts from 'echarts'
import { fetchFeatures, isMock } from '@/api'
import { getChartTheme, getChartColors } from '@/utils/theme.js'

const method = ref('calibrate')
const stage = ref('after')
const loading = ref(false)
const scatterRef = ref(null)
let chart = null
let lastData = null

const labelColors = ['#409EFF', '#67C23A', '#E6A23C', '#F56C6C', '#a78bfa', '#1abc9c', '#ec4899']

async function doRefresh() {
  loading.value = true
  try {
    const data = await fetchFeatures({ method: method.value, stage: stage.value })
    lastData = data
    nextTick(() => renderChart(data))
  } catch (e) {
    ElMessage.error('加载失败：' + (e.message || e))
  } finally {
    loading.value = false
  }
}

function renderChart(data) {
  if (!scatterRef.value) return
  if (chart) chart.dispose()
  chart = echarts.init(scatterRef.value, getChartTheme())

  const colors = getChartColors()
  const points = data.points || []
  const labels = [...new Set(points.map(p => p.label))].sort((a, b) => a - b)

  const isLight = document.documentElement.classList.contains('theme-light')
  const borderColor = isLight ? '#fff' : '#fff'

  const series = labels.map(label => {
    const lp = points.filter(p => p.label === label)
    return {
      name: `Label ${label}`,
      type: 'scatter',
      symbolSize: v => v[3] === 'prototype' ? 18 : 10,
      symbol: v => {
        if (v[3] === 'prototype') return 'diamond'
        if (v[3] === 'query') return 'rect'
        return 'circle'
      },
      itemStyle: {
        color: labelColors[label % labelColors.length],
        borderColor,
        borderWidth: 1,
        opacity: 0.9
      },
      data: lp.map(p => [p.x, p.y, p.label, p.kind])
    }
  })

  chart.setOption({
    backgroundColor: 'transparent',
    legend: { top: 0, textStyle: { color: colors.label } },
    tooltip: {
      trigger: 'item',
      formatter: p => `Label ${p.data[2]}<br/><b>${p.data[3]}</b><br/>(${p.data[0].toFixed(3)}, ${p.data[1].toFixed(3)})`
    },
    grid: { left: 50, right: 30, top: 50, bottom: 50 },
    xAxis: {
      name: 'Dim 1',
      nameTextStyle: { color: colors.label },
      axisLine: { lineStyle: { color: colors.line } },
      splitLine: { lineStyle: { color: colors.splitLine } },
      axisLabel: { color: colors.label }
    },
    yAxis: {
      name: 'Dim 2',
      nameTextStyle: { color: colors.label },
      axisLine: { lineStyle: { color: colors.line } },
      splitLine: { lineStyle: { color: colors.splitLine } },
      axisLabel: { color: colors.label }
    },
    series
  })
}

function resize() { chart?.resize() }
function onThemeChanged() {
  if (lastData) nextTick(() => renderChart(lastData))
}

onMounted(() => {
  doRefresh()
  window.addEventListener('resize', resize)
  window.addEventListener('theme-changed', onThemeChanged)
})
onBeforeUnmount(() => {
  window.removeEventListener('resize', resize)
  window.removeEventListener('theme-changed', onThemeChanged)
  chart?.dispose()
})
</script>

<style scoped>
.features-page { padding: 4px; }
.ctrl-row { display: flex; gap: 20px; flex-wrap: wrap; align-items: flex-end; }
.ctrl-label { font-size: 12px; color: var(--el-text-color-secondary); margin-bottom: 6px; }
.main-title {
  display: flex;
  justify-content: space-between;
  align-items: center;
}
.kind-legend {
  margin-left: auto;
  font-size: 12px;
  color: var(--el-text-color-secondary);
  font-weight: normal;
  display: flex;
  gap: 14px;
  align-items: center;
}
.kind-legend .dot {
  display: inline-block;
  width: 12px; height: 12px;
  vertical-align: middle;
  margin-right: 4px;
}
.kind-legend .dot.c { background: #409EFF; border-radius: 50%; }
.kind-legend .dot.s { background: #67C23A; border-radius: 2px; }
.kind-legend .dot.d { background: #E6A23C; transform: rotate(45deg); }
.kind-legend span { white-space: nowrap; }

.scatter { width: 100%; height: 520px; }
.legend-note { font-size: 12px; color: var(--el-text-color-secondary); line-height: 1.7; }
.legend-note strong { color: var(--el-text-color-primary); }
</style>

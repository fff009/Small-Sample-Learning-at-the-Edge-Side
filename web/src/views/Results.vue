<template>
  <div class="results-page">
    <div class="page-title">实验结果看板</div>
    <div class="page-subtitle">四组方法 × 200 Episodes 的真实对照实验{{ isMock ? '（Mock 预览）' : '' }}</div>

    <div class="card">
      <div class="card-title">准确率汇总</div>
      <el-table :data="summary" stripe style="width:100%" :border="false" v-loading="loading">
        <el-table-column prop="method" label="方法" width="150">
          <template #default="{ row }">
            <el-tag :type="methodTagType(row.method)" effect="dark" class="tag-method">
              {{ row.method }}
            </el-tag>
          </template>
        </el-table-column>
        <el-table-column prop="shot" label="Shot" width="70" />
        <el-table-column prop="episodes" label="Episodes" width="90" />
        <el-table-column prop="seed" label="Seed" width="70" />
        <el-table-column label="Accuracy Mean ± 95% CI">
          <template #default="{ row }">
            <span class="acc-mean">{{ (row.accuracyMean*100).toFixed(1) }}%</span>
            <span class="acc-ci">± {{ (row.accuracyCi95*100).toFixed(1) }}%</span>
          </template>
        </el-table-column>
        <el-table-column label="Shift Before → After">
          <template #default="{ row }">
            <span class="shift-before">{{ row.shiftBefore }}</span>
            <el-icon class="arrow"><ArrowRight /></el-icon>
            <span class="shift-after">{{ row.shiftAfter }}</span>
          </template>
        </el-table-column>
      </el-table>
    </div>

    <div class="card">
      <div class="card-title">Accuracy 对比</div>
      <div ref="barRef" class="chart"></div>
    </div>

    <div class="card">
      <div class="card-title">训练曲线</div>
      <div class="curve-toolbar">
        <span class="curve-label">显示方法：</span>
        <el-select v-model="curveMethod" style="width:200px" multiple collapse-tags>
          <el-option v-for="m in methodList" :key="m" :label="m" :value="m" />
        </el-select>
      </div>
      <div ref="lineRef" class="chart"></div>
    </div>
  </div>
</template>

<script setup>
import { ref, computed, nextTick, onMounted, onBeforeUnmount, watch } from 'vue'
import { ElMessage } from 'element-plus'
import { ArrowRight } from '@element-plus/icons-vue'
import * as echarts from 'echarts'
import { fetchSummary, fetchCurves, isMock } from '@/api'
import { getChartTheme, getChartColors } from '@/utils/theme.js'

const loading = ref(true)
const summary = ref([])
const curves = ref([])

async function loadData() {
  loading.value = true
  try {
    const [s, c] = await Promise.all([fetchSummary(), fetchCurves()])
    summary.value = s.results || []
    curves.value = c.curves || []
    console.log('[Results] summary:', summary.value)
    console.log('[Results] curves:', curves.value)
    console.log('[Results] methodList:', methodList.value)
    console.log('[Results] curveMethod (before):', curveMethod.value)
  } catch (e) {
    ElMessage.error('加载失败：' + (e.message || e))
  } finally {
    loading.value = false
    nextTick(() => { renderBar(); renderLine() })
  }
}

const methodTagType = (m) => ({
  baseline: 'info',
  calibrate: 'warning',
  calibrate_align: 'primary',
  adaptive: 'success'
}[m] || '')

const methodList = computed(() => {
  const set = new Set()
  curves.value.forEach(c => set.add(c.method))
  if (set.size === 0) {
    summary.value.forEach(s => set.add(s.method))
  }
  return Array.from(set)
})

const curveMethod = ref([])
watch(methodList, (list) => {
  if (list.length > 0 && curveMethod.value.length === 0) {
    curveMethod.value = [list[0]]
  }
}, { immediate: true })

const barRef = ref(null)
const lineRef = ref(null)
let barChart = null
let lineChart = null

function renderBar() {
  if (!barRef.value) return
  if (barChart) barChart.dispose()
  barChart = echarts.init(barRef.value, getChartTheme())

  const colors = getChartColors()
  const s = summary.value
  if (s.length === 0) return

  barChart.setOption({
    backgroundColor: 'transparent',
    tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' } },
    grid: { left: 80, right: 40, top: 40, bottom: 40 },
    xAxis: {
      type: 'category',
      data: s.map(d => `${d.method} (seed ${d.seed})`),
      axisLine: { lineStyle: { color: colors.line } },
      axisLabel: { color: colors.label }
    },
    yAxis: {
      type: 'value',
      axisLine: { lineStyle: { color: colors.line } },
      splitLine: { lineStyle: { color: colors.splitLine } },
      axisLabel: { color: colors.label, formatter: '{value}%' }
    },
    series: [{
      name: 'Accuracy',
      type: 'bar',
      barWidth: 50,
      itemStyle: {
        borderRadius: [8, 8, 0, 0],
        color: new echarts.graphic.LinearGradient(0, 0, 0, 1, [
          { offset: 0, color: '#66b1ff' },
          { offset: 1, color: '#409EFF' }
        ])
      },
      data: s.map(d => +(d.accuracyMean * 100).toFixed(2))
    }]
  })
}

function renderLine() {
  if (!lineRef.value) return
  if (lineChart) lineChart.dispose()
  lineChart = echarts.init(lineRef.value, getChartTheme())

  const colors = getChartColors()
  const selected = curveMethod.value
  if (selected.length === 0 && curves.value.length === 0) return

  const filtered = curves.value.filter(c => selected.includes(c.method))

  const epochSet = new Set()
  filtered.forEach(c => epochSet.add(c.epoch))
  const epochs = Array.from(epochSet).sort((a, b) => a - b)

  const series = []
  const lossColors = ['#F56C6C', '#E6A23C', '#F56C6C', '#E6A23C']
  const accColors = ['#67C23A', '#409EFF', '#67C23A', '#409EFF']

  selected.forEach((m, idx) => {
    const mData = filtered.filter(c => c.method === m)
    series.push({
      name: `${m} Loss`,
      type: 'line',
      smooth: true,
      symbolSize: 8,
      lineStyle: { width: 3, color: lossColors[idx % lossColors.length] },
      itemStyle: { color: lossColors[idx % lossColors.length] },
      areaStyle: {
        color: new echarts.graphic.LinearGradient(0, 0, 0, 1, [
          { offset: 0, color: lossColors[idx % lossColors.length] + '40' },
          { offset: 1, color: lossColors[idx % lossColors.length] + '05' }
        ])
      },
      data: epochs.map(e => {
        const found = mData.find(d => d.epoch === e)
        return found ? found.trainLoss : null
      })
    })
    series.push({
      name: `${m} Accuracy`,
      type: 'line',
      smooth: true,
      symbolSize: 8,
      yAxisIndex: 1,
      lineStyle: { width: 3, color: accColors[idx % accColors.length] },
      itemStyle: { color: accColors[idx % accColors.length] },
      areaStyle: {
        color: new echarts.graphic.LinearGradient(0, 0, 0, 1, [
          { offset: 0, color: accColors[idx % accColors.length] + '40' },
          { offset: 1, color: accColors[idx % accColors.length] + '05' }
        ])
      },
      data: epochs.map(e => {
        const found = mData.find(d => d.epoch === e)
        return found ? +(found.trainAccuracy * 100).toFixed(1) : null
      })
    })
  })

  lineChart.setOption({
    backgroundColor: 'transparent',
    legend: { top: 0, textStyle: { color: colors.label } },
    tooltip: { trigger: 'axis' },
    grid: { left: 60, right: 60, top: 50, bottom: 40 },
    xAxis: {
      type: 'category',
      data: epochs.map(e => 'epoch ' + e),
      axisLine: { lineStyle: { color: colors.line } },
      axisLabel: { color: colors.label }
    },
    yAxis: [
      {
        type: 'value', name: 'Loss',
        nameTextStyle: { color: colors.label },
        axisLine: { lineStyle: { color: colors.line } },
        splitLine: { lineStyle: { color: colors.splitLine } },
        axisLabel: { color: colors.label }
      },
      {
        type: 'value', name: 'Accuracy (%)', min: 0,
        nameTextStyle: { color: colors.label },
        axisLine: { lineStyle: { color: colors.line } },
        splitLine: { show: false },
        axisLabel: { color: colors.label }
      }
    ],
    series
  })
}

watch(curveMethod, () => nextTick(renderLine))

function resize() {
  barChart?.resize()
  lineChart?.resize()
}
function onThemeChanged() {
  nextTick(() => { renderBar(); renderLine() })
}

onMounted(() => {
  loadData()
  window.addEventListener('resize', resize)
  window.addEventListener('theme-changed', onThemeChanged)
})
onBeforeUnmount(() => {
  window.removeEventListener('resize', resize)
  window.removeEventListener('theme-changed', onThemeChanged)
  barChart?.dispose()
  lineChart?.dispose()
})
</script>

<style scoped>
.results-page { padding: 4px; }
.chart { width: 100%; height: 380px; }
.chart + .chart { height: 360px; }
.curve-toolbar { display: flex; align-items: center; gap: 16px; margin-bottom: 12px; }
.curve-label { font-size: 13px; color: var(--el-text-color-secondary); }
.acc-mean { font-weight: 700; color: #66b1ff; }
.acc-ci { color: var(--el-text-color-regular); margin-left: 6px; }
.shift-before { color: var(--el-text-color-regular); }
.shift-after { color: #67C23A; font-weight: 600; }
.arrow { vertical-align: middle; margin: 0 8px; color: #E6A23C; }
</style>

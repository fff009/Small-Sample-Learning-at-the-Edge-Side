<template>
  <aside class="sidebar">
    <div class="sidebar-logo">🎯 原型网络实验平台</div>
    <el-menu
      router
      :default-active="activeMenu"
      class="side-menu"
      background-color="transparent"
      text-color="#a0a0a0"
      active-text-color="#ffffff">
      <el-menu-item index="/demo">
        <el-icon><DataAnalysis /></el-icon>
        <span style="margin-left:10px">小样本分类演示</span>
      </el-menu-item>
      <el-menu-item index="/results">
        <el-icon><TrendCharts /></el-icon>
        <span style="margin-left:10px">实验结果看板</span>
      </el-menu-item>
      <el-menu-item index="/features">
        <el-icon><Search /></el-icon>
        <span style="margin-left:10px">特征可视化</span>
      </el-menu-item>
    </el-menu>
    <div class="sidebar-foot">
      <span class="mock-badge" v-if="isMock">📦 Mock 模式</span>
      <span class="mock-badge" v-else>🔌 API 模式</span>
    </div>
  </aside>
</template>

<script setup>
import { computed } from 'vue'
import { useRoute } from 'vue-router'
import { DataAnalysis, TrendCharts, Search } from '@element-plus/icons-vue'

const route = useRoute()
const activeMenu = computed(() => route.path)
const isMock = computed(() => import.meta.env.VITE_API_BASE_URL === 'mock')
</script>

<style scoped>
.sidebar {
  width: 230px;
  flex-shrink: 0;
  background: linear-gradient(180deg, var(--bg-sidebar-from) 0%, var(--bg-sidebar-to) 100%);
  border-right: 1px solid var(--el-border-color);
  padding: 24px 0;
  position: sticky;
  top: 0;
  height: 100vh;
  display: flex;
  flex-direction: column;
  transition: background 0.3s ease, border-color 0.3s ease;
}
.sidebar-logo {
  padding: 0 24px 28px;
  font-size: 16px;
  font-weight: 700;
  background: linear-gradient(90deg, #409EFF, #66b1ff);
  -webkit-background-clip: text;
  background-clip: text;
  -webkit-text-fill-color: transparent;
  letter-spacing: 1px;
  border-bottom: 1px solid var(--el-border-color);
  margin-bottom: 18px;
}
.side-menu { background: transparent !important; border-right: none !important; flex: 1; }
.side-menu .el-menu-item {
  color: var(--el-text-color-regular) !important;
  margin: 4px 12px;
  border-radius: 8px !important;
  height: 44px !important;
  line-height: 44px !important;
}
.side-menu .el-menu-item:hover {
  background: rgba(64, 158, 255, 0.12) !important;
  color: var(--el-color-primary-light-3) !important;
}
.side-menu .el-menu-item.is-active {
  background: linear-gradient(90deg, rgba(64, 158, 255, 0.25), rgba(64, 158, 255, 0.05)) !important;
  color: #fff !important;
  font-weight: 600;
  box-shadow: inset 3px 0 0 var(--el-color-primary);
}

html.theme-light .sidebar-logo {
  background: linear-gradient(90deg, #1f2d3d, #337ecc);
  -webkit-background-clip: text;
  background-clip: text;
  -webkit-text-fill-color: transparent;
}
html.theme-light .side-menu .el-menu-item {
  color: #4b5563 !important;
  font-weight: 500;
}
html.theme-light .side-menu .el-menu-item:hover {
  background: #ecf5ff !important;
  color: #337ecc !important;
}
html.theme-light .side-menu .el-menu-item.is-active {
  background: linear-gradient(90deg, rgba(64, 158, 255, 0.20), rgba(64, 158, 255, 0.02)) !important;
  color: #337ecc !important;
  font-weight: 700;
}
html.theme-light .mock-badge {
  background: #ecf5ff;
  color: #337ecc;
}
.sidebar-foot {
  padding: 16px 24px 0;
  border-top: 1px solid var(--el-border-color);
  text-align: center;
}
.mock-badge {
  display: inline-block;
  padding: 4px 10px;
  border-radius: 12px;
  font-size: 12px;
  background: rgba(64, 158, 255, 0.15);
  color: var(--el-color-primary-light-3);
  font-weight: 600;
}
</style>

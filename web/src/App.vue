<template>
  <div class="app">
    <Sidebar />
    <main class="main">
      <div class="topbar">
        <div class="topbar-left"></div>
        <div class="theme-toggle" @click="toggleTheme" :title="isLight ? '切到深色模式' : '切到浅色模式'">
          <el-icon v-if="isLight" :size="18"><Moon /></el-icon>
          <el-icon v-else :size="18"><Sunny /></el-icon>
        </div>
      </div>
      <router-view v-slot="{ Component }">
        <transition name="fade" mode="out-in">
          <component :is="Component" />
        </transition>
      </router-view>
    </main>
  </div>
</template>

<script setup>
import { ref, onMounted } from 'vue'
import Sidebar from '@/components/Sidebar.vue'
import { Moon, Sunny } from '@element-plus/icons-vue'

const isLight = ref(false)

function applyTheme() {
  if (isLight.value) {
    document.documentElement.classList.add('theme-light')
  } else {
    document.documentElement.classList.remove('theme-light')
  }
}

function toggleTheme() {
  isLight.value = !isLight.value
  applyTheme()
  localStorage.setItem('app-theme', isLight.value ? 'light' : 'dark')
  window.dispatchEvent(new CustomEvent('theme-changed'))
}

onMounted(() => {
  const saved = localStorage.getItem('app-theme')
  if (saved === 'light') {
    isLight.value = true
  }
  applyTheme()
})
</script>

<style scoped>
.app { display: flex; min-height: 100vh; }
.main { flex: 1; padding: 28px 32px; overflow-x: hidden; }
.topbar {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 12px;
}
.theme-toggle {
  width: 40px; height: 40px;
  border-radius: 50%;
  display: flex;
  align-items: center;
  justify-content: center;
  background: linear-gradient(135deg, rgba(64,158,255,0.15), rgba(64,158,255,0.05));
  border: 1px solid var(--el-border-color);
  color: var(--el-color-primary-light-3);
  cursor: pointer;
  transition: transform 0.2s ease, box-shadow 0.2s ease, background 0.2s ease, color 0.2s ease;
}
.theme-toggle:hover {
  transform: scale(1.08) rotate(15deg);
  box-shadow: 0 4px 14px rgba(64,158,255,0.35);
}
.theme-toggle:active { transform: scale(0.92); }
html.theme-light .theme-toggle {
  background: #fff;
  color: var(--el-color-primary);
  box-shadow: 0 2px 8px rgba(64,158,255,0.1);
}
html.theme-light .theme-toggle:hover {
  box-shadow: 0 4px 14px rgba(64,158,255,0.25);
}
</style>

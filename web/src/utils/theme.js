export function isLightTheme() {
  return document.documentElement.classList.contains('theme-light')
}

export function getChartTheme() {
  return isLightTheme() ? undefined : 'dark'
}

export function getChartColors() {
  if (isLightTheme()) {
    return {
      line: '#e4e7ed',
      splitLine: '#ebeff5',
      label: '#606266',
      gridText: '#606266'
    }
  }
  return {
    line: '#2a2a4a',
    splitLine: '#22223e',
    label: '#a0a0a0',
    gridText: '#a0a0a0'
  }
}

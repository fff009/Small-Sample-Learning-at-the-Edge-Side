# Web 前端

由 `feature/web-ui` 分支负责人独立实现。推荐 Vue 3 + Element Plus + ECharts + Axios；也可以退化为单 HTML，但页面与 API 字段不变。

页面：

1. 小样本分类演示。
2. 四组实验结果看板。
3. 校准和原型更新前后的特征可视化。

开发阶段读取 `../mocks/` 中的 JSON，不等待 Java 后端。前端不实现训练、校准或降维算法。

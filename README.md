# 手写数字识别实验室
基于 Digits 数据集的机器学习课程项目，对比 KNN、逻辑回归与 RBF-SVM，并提供浏览器交互界面。训练时使用固定随机种子的分层划分。无需 GPU 或外部数据下载。

## Windows / macOS / Linux
安装 Python 3.10 或更新版本，打开项目目录终端，执行：
```bash
python -m pip install -r requirements.txt
python app.py
```
浏览器打开 http://127.0.0.1:8000 。点击“测试集样本”，再点击“开始识别”。也可以在 8×8 网格中手动绘制；手绘输入与训练数据分布不同，准确率不保证。Ctrl+C 关闭服务。

## 复现实验
```bash
python model.py
```
输出准确率、Macro-F1、混淆矩阵与训练时长。训练时长因机器而异。`results.json` 是一次真实运行的记录。

## 结构
- `model.py`：数据划分、训练、评估
- `app.py`：本地 HTTP 服务与输入验证
- `static/index.html`：浏览器界面
- `results.json`：实验记录

数据来源：[scikit-learn Digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)。

# SmartCam Studio

一款面向 Windows 11 的高性能 **AI 智能虚拟摄像头演播台**，基于 **PySide6 + ONNX Runtime (DirectML GPU) + MediaPipe 478点 3D 面部网格 + RVM 时序抠像 + 1€ 自适应跟焦** 构建，可直接输出至 `OBS Virtual Camera` 供腾讯会议、Zoom、Teams、Discord、OBS 及浏览器调用。

---

## 核心特性

- **零界面阻塞 · 满帧 30+ FPS 管线**
  - 原生 `Qt6 Multimedia` 适配 Windows 11 AI PC（兼容 `Windows Studio Effects` 帧服务器），后台工作线程硬件直解 `NV12` 视频流（主线程耗时 `< 0.08 ms`）。
  - **UVC 硬件防降帧引擎**：通过 DirectShow `IAMCameraControl` 自动解除笔记本摄像头暗光慢门锁 15 帧问题，配合软件柔光补光稳定满帧 `30 FPS`。
- **本地麦克风降噪**
  - 摄像头和麦克风独立开启。麦克风默认启用 RNNoise 基础降噪，支持静音、输出电平、输入设备切换和降噪开关。
  - 通话、游戏或直播时可点「炸麦」增添失真音色。特效默认关闭，关麦后恢复原声；静音优先。
  - 设置可开启开机启动。每次启动均只待机，点击开启后才采集；最小化保留输出，关闭窗口停止采集。
- **AI 发丝级实时背景替换（RobustVideoMatting ONNX）**
  - DXGI 自动绑定独立显卡（RTX GPU DirectML 加速，单帧 `~10 ms`），支持**原景直出 / 光学景深虚化 / 内置演播厅与自定义图片 / MP4 动态循环视频 / 纯色与绿幕**。
- **478 点 3D 人像美颜塑形**
  - 基于 478 点面部网格精确抠出皮肤区域并自动挖空眉、眼、唇（磨皮不糊五官与发丝，空景绝不误伤背景）。
  - 内置 `自然裸妆` / `高清上镜` / `精致女神` 预设，支持 **AI 磨皮、冷白皮美白、苹果肌腮红与唇彩、自然 V 脸、虹膜大眼+眼神光、鼻翼收窄**。
- **8 款实时跟脸搞怪特效**
  - 单遍 1/4 分辨率局部液化场（`< 1 ms`）：`大头萌娃`、`外星大眼`、`小丑红鼻（3D 高光鼻头）`、`裂口大嘴`、`柠檬酸脸`、`旋涡扭曲`、`哈哈魔镜`、`漫画波普`。
- **1€ Filter 电影级智能头部追踪（Center Stage）**
  - 采用 CHI 经典 **1€ 自适应速度滤波 + 颅骨刚性锚点 + 亚像素仿射变焦 + 3D 视线留白（Lead-Room）**，静止零微抖、说话不乱晃、端杯挡脸零突兀变焦。

---

## 快速开始（源码运行）

### 1. 环境准备
- Windows 10 / 11（64-bit），Python 3.11+
- 仓库和安装包已内置 32/64 位 `OBS Virtual Camera` 驱动，启动时会检查并修复当前用户的摄像头注册。

```powershell
git clone https://github.com/Olaboom/SmartCamStudio.git
cd SmartCamStudio

python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
.\.venv\Scripts\python main.py
```

### 2. 打包独立单文件安装程序
```powershell
.\.venv\Scripts\pip install pyinstaller
.\.venv\Scripts\pyinstaller --noconfirm --clean SmartCamStudio.spec
.\.venv\Scripts\python packaging\build_setup.py
```
生成的独立安装包位于 `release\SmartCamStudio_Setup_v<版本号>.exe`。

### 3. 在微信中使用

**摄像头**：打开 SmartCam Studio，点击「开启摄像头」，确认状态显示「虚拟摄像头运行中」，然后在微信的摄像头选择中选用 `OBS Virtual Camera`。
首次安装或修复驱动后，如果微信列表未刷新，从微信托盘菜单退出并重新打开微信。
绿色 ON AIR 状态仅在输出已成功开启时显示。等待画面或驱动注册失败会显示对应状态。

**麦克风**：

1. 首次使用需自行安装 [VB-CABLE](https://vb-audio.com/Cable/) 并按厂商指引重启。SmartCam 不捆绑驱动，也不会更改 Windows 的默认麦克风。
2. 在 SmartCam 设置里按需选择耳麦或内置麦克风，点击「开启麦克风」，确认电平随讲话变化。
3. 在微信音视频设备设置的麦克风列表中选择 `CABLE Output (VB-Audio Virtual Cable)`（如当前客户端支持手动选择），**扬声器仍选耳机或实际扬声器**。若新装后未显示，请从托盘彻底退出并重新打开微信和 SmartCam。
4. 用语音通话分别测试开启、关闭「基础降噪」时对方听到的风扇声和讲话声。静音会输出静音信号；「关闭麦克风」才会释放采集设备。
5. 收音时点击「炸麦」可切换效果，音频继续输出到原虚拟麦克风。特效在基础降噪之后处理，并限制失真信号的峰值。

音频在本机实时处理，SmartCam 不保存音频，不建立声纹。基础降噪主要面向风扇等环境声，不用于区分本人和同时说话的人。

---

## 项目结构

```text
SmartCamStudio/
├── main.py                      # 应用入口（含单实例唤醒保护与系统托盘）
├── SmartCamStudio.spec          # PyInstaller 独立打包配置
├── packaging/                   # 单文件图形化安装向导与构建脚本
├── scripts/download_models.py   # ONNX 模型下载与演播厅背景生成脚本
├── models/                      # YuNet / 478-pt FaceMesh / RVM ONNX 模型
├── presets/                     # 内置高清演播厅背景与图标
├── src/
│   ├── config.py                # 配置持久化（兼容源码与 PyInstaller 独立运行）
│   ├── audio/                   # 48 kHz 本地降噪和 Windows 虚拟音频路由
│   ├── camera/                  # QtMultimedia NV12 采集、UVC 防降帧、OBS 虚拟相机输出
│   ├── vision/                  # 1€ 滤波、478点网格、跟焦、AI美颜、搞怪滤镜、RVM抠图、调色
│   ├── pipeline/processor.py    # 后台高吞吐视觉合成流水线
│   └── ui/                      # 专业光学监视器暗色界面与自定义硬件手感控件
└── tests/                       # 全管线基准与 GUI 端到端自动化测试
```

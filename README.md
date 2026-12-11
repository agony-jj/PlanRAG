<h1 align="center">教策云枢 · PlanRAG</h1>
<p align="center"><strong>用已有教学资料生成可编辑的教案</strong></p>
<p align="center">
  <a href="#环境准备">环境准备</a> ·
  <a href="#上传教学资料">上传资料</a> ·
  <a href="#生成教案">生成教案</a> ·
  <a href="#技术选型与模型配置">技术选型</a>
</p>

PlanRAG 是面向教师备课的 RAG 原型。它把课件、教案、PDF 和图片整理为可检索的教学知识单元，再根据自然语言需求检索相关资料并生成 Word 教案。

| 模式 | 输入 | 产物 |
| --- | --- | --- |
| **上传入库** | PPTX、DOCX、PDF、PNG、JPG/JPEG，支持目录批量导入 | 本地 SQLite 知识库 |
| **生成教案** | 学科、年级、课时等自然语言教学需求 | 可编辑的 `lesson.docx` 与参考资料来源 |

完成环境配置后，可用以下两条命令上传资料和生成教案。

```powershell
python -m planrag upload ".\教学资料.pptx"
python -m planrag generate --text "请为小学三年级数学设计除法估算教案，1课时40分钟，包含导入、例题、练习和总结。"
```

两种模式已完成在线功能验收。教师可在 Word 中复核教学内容、练习答案和引用。

## 技术选型与模型配置

| 部分 | 实现 |
| --- | --- |
| 开发环境 | Python 3.11；主要在 Windows + PowerShell 下验收 |
| 文档解析 | python-pptx、python-docx、lxml、PyMuPDF、Pillow |
| PPTX 页面渲染 | LibreOffice 将课件转成 PDF，再提取页面图像 |
| 数据结构与校验 | Pydantic；LangChain Document 与文本分块组件 |
| 存储与检索 | SQLite 保存正文、元信息和向量；NumPy 计算相似度 |
| 教案导出 | python-docx，原生标题、活动表格、练习答案和来源附录 |

模型通过远程 API 调用，无需本地部署大模型，也不要求 CUDA、PyTorch 或独立显卡。

| 用途 | 代码中的默认模型 ID | 配置 |
| --- | --- | --- |
| OCR | `qwen-vl-ocr` | 阿里云百炼原生 API |
| Embedding | `text-embedding-v4` | 阿里云百炼原生 API，1024 维 |
| 教学标注、需求理解、教案生成 | `deepseek-flash` | DeepSeek API，显式开启思考模式，默认 high |

以上为项目配置值，账号需具备对应模型的调用权限，调用会产生 API 用量费用。代码默认输出预算为 8192 tokens，下文将其设置为 32768，以容纳思考过程和完整教案。

<details>
<summary>检索策略与依赖说明</summary>

检索分别对知识标签、知识组织结构和教学元信息组合计算向量相似度，默认权重为 **0.5 / 0.3 / 0.2**。流程初筛 50 个单元，正文精排保留 20 个块，最后通过去重和 MMR 选出 5 组材料。MMR 系数为 0.7。

依赖清单中的 LangGraph、jieba 和 rank-bm25 属于早期预留包。当前检索使用 SQLite 和 NumPy。

</details>

## 环境准备

### 1. 获取项目并安装依赖

克隆或下载仓库，在项目根目录打开 PowerShell。安装 Miniconda 或 Anaconda 后执行：

```powershell
conda create -n planrag python=3.11 -y
conda activate planrag
python -m pip install --upgrade pip
python -m pip install -e .
```

`pip install -e .` 会根据 `requirements.txt` 安装运行依赖，并以可编辑方式安装项目。默认数据路径基于源码位置计算，建议按上述方式运行源码仓库。

### 2. 安装 LibreOffice

PPTX 完整解析需要 LibreOffice。安装后，如果程序未自动找到它，在当前终端指定实际安装路径：

```powershell
$env:PLANRAG_LIBREOFFICE_PATH = 'C:\Program Files\LibreOffice\program\soffice.exe'
Test-Path $env:PLANRAG_LIBREOFFICE_PATH
```

路径存在时返回 True。Microsoft Word 不是运行时必需依赖，DOCX 导出由 python-docx 完成。

### 3. 设置 API Key 与服务地址

准备 DeepSeek 和阿里云百炼的 API Key，在运行项目的**同一个 PowerShell 窗口**执行：

```powershell
$env:DEEPSEEK_API_KEY = [System.Net.NetworkCredential]::new('', (Read-Host 'DeepSeek API Key' -AsSecureString)).Password
$env:DASHSCOPE_API_KEY = [System.Net.NetworkCredential]::new('', (Read-Host '百炼 API Key' -AsSecureString)).Password

$env:PLANRAG_DEEPSEEK_BASE_URL = 'https://api.deepseek.com'
$env:PLANRAG_DEEPSEEK_MODEL = 'deepseek-flash'
$env:PLANRAG_DEEPSEEK_REASONING_EFFORT = 'high'
$env:PLANRAG_DEEPSEEK_MAX_TOKENS = '32768'

$env:PLANRAG_DASHSCOPE_BASE_URL = 'https://dashscope.aliyuncs.com/api/v1'
$env:PLANRAG_EMBEDDING_BASE_URL = 'https://dashscope.aliyuncs.com/api/v1'
```

百炼地址应与账号地域和业务空间一致；上述为项目验收使用的地址。OCR 与 Embedding 使用以 `/api/v1` 结尾的原生接口，不要替换为 `/compatible-mode/v1`。

密钥仅从进程环境变量读取，不写入项目配置；项目不读取 `.env` 密钥文件。关闭终端后，下次运行需重新设置。不要将真实 Key 写入代码或提交到 GitHub。

## 上传教学资料

首次使用先上传资料，系统会创建本地知识库。文件路径替换为自己的资料路径。

上传单个文件：

```powershell
python -m planrag upload ".\教学资料.pptx"
```

上传多个文件：

```powershell
python -m planrag upload ".\教学资料.docx" ".\教学资料.pdf" ".\教学资料.png"
```

批量处理目录；加 `--recursive` 时包含子目录：

```powershell
python -m planrag upload ".\教学资源" --recursive
```

系统逐份完成解析、标注、Document 转换和入库。单份失败不阻止其他资料继续处理；重复上传支持缓存复用。终端显示阶段进度，最后输出 JSON 摘要。

<details>
<summary>默认产物目录、续跑与其他选项</summary>

```text
data/
├── upload-stage5-live.db          SQLite 知识库
└── upload-stage5-live-runs/
    └── <run_id>/
        ├── run.json              执行状态和资源统计
        ├── execution.log         阶段日志
        └── ...                   各份资料的中间产物
```

这些默认名称沿用了开发验收时的路径，无需手动创建或下载测试数据库。默认值集中在 [cli_defaults.py](src/planrag/cli_defaults.py)。

失败后检查任务记录，确认原任务已停止，再执行续跑：

```powershell
python -m planrag upload --resume ".\data\upload-stage5-live-runs\实际任务ID"
```

| 选项 | 效果 |
| --- | --- |
| `--no-cache` | 跳过上传产物缓存 |
| `--quiet` | 隐藏终端阶段进度 |
| `--native-only` | 仅使用原生内容解析。标注和 Embedding 仍可调用 API |

</details>

## 生成教案

确认知识库中已有相关资料后，描述主题、学科、年级、课时及教学要求：

```powershell
python -m planrag generate --text "请为小学三年级数学设计除法估算教案，1课时40分钟，包含生活情境导入、骑行路程估算例题、课堂练习和方法总结。教材版本未指定。"
```

也可以把需求保存为 UTF-8 编码的 `教学需求.txt`，再从文件读取。

```powershell
python -m planrag generate --text-file ".\教学需求.txt"
```

程序自动执行需求解析、检索、生成、校验和导出。模型负责内容生成；程序检查 Schema、课时时长、ID 关系和引用编号。需求缺少必要信息时返回 needs_input 与待补充问题，补充后重新运行。

> [!TIP]
> 终端返回 `"status": "success"` 后，可以按返回的 `docx` 路径打开教案。每次生成使用独立目录。

教案包含基本信息、学情分析、目标、重点难点、教学准备、活动表格、练习及答案、作业、板书、反思提示和来源附录。

<details>
<summary>完整产物目录与导出失败处理</summary>


```text
data/lessons/<时间戳-随机后缀>/
├── lesson.docx          可编辑教案
├── lesson.json          结构化教案
├── sources.json         来源映射
├── run.json             整体执行结果
├── execution.log        阶段日志
├── request.json         解析后的需求
├── query.json           检索条件
├── retrieval.json       检索结果
├── context.json         生成上下文
└── generation.json      模型用量与校验结果
```

没有检索结果或生成校验失败时，流程停止并记录失败阶段。当前生成流程没有自动内容修复或整条流水线续跑。若仅导出失败，可以复用 JSON，无需重新调用模型：

```powershell
python -m planrag.lesson_export_cli --lesson ".\实际输出目录\lesson.json" --sources ".\实际输出目录\sources.json" --output ".\实际输出目录\lesson.docx"
```

导出拒绝覆盖已有目标。成功状态表示程序契约通过，仍需教师检查事实、答案、原创补充、引用支撑和实际分页。

</details>

## 自定义路径与测试

日常使用可省略存储参数。需要独立知识库时：

```powershell
python -m planrag upload ".\教学资源" --recursive --db ".\data\my-kb.db" --output-root ".\data\my-uploads"
python -m planrag generate --text "你的完整教学需求" --db ".\data\my-kb.db" --uploads-root ".\data\my-uploads" --output-dir ".\data\my-lesson"
```

两种模式须使用同一数据库；生成时的 uploads-root 对应上传时的 output-root，用于定位来源。生成输出目录须为空或不存在。默认数据路径按源码目录定位；输入文件的相对路径按当前终端目录解释。

```powershell
python -m planrag upload --help
python -m planrag generate --help
python -m unittest discover -s tests
```

离线测试使用模拟模型响应，不产生真实 API 费用。上传全部成功退出码为 0，资源失败或部分失败为 2；生成成功为 0，需求待补充或无结果为 2；一般错误为 1，键盘中断为 130。排查时先查看 run.json 和 execution.log。


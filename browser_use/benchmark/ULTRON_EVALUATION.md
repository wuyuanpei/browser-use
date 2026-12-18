# Browser Use → Ultron 评测使用指南

可以先跑 Browser Use，稍后再评。最短路径是用本仓库的**基线测试台**执行任务，保存批次目录，再把选中的运行交给导出器。已有测试台批次可从第 2 步开始；已有 Ultron `judge.json` 可直接跳到第 4 步。

| 你手里有什么 | 从哪里开始 |
|---|---|
| 只有任务，想测 Browser Use 或 BU×Jev | 第 1 步，选执行模式后运行 |
| 工作台生成的 `<批次>/<case_id>/attempt-01/trace.json` 等文件 | 第 2 步，保留批次级文件并选择每题的一次运行 |
| 普通 SDK 的 `Agent.save_history()`、截图或单份最终答案 | 目前没有这种格式的直接导入命令。可用基线测试台重新运行；要复用旧记录，需要先映射到本文的输入契约 |
| 已有 `prepared/query.json` 和逐题 `trace.md` | 第 3 步，用外部 judger 判分 |
| 已有逐题 `judge.json` 和 `execution_metrics.json` | 第 4 步，离线汇总。BU 侧还需要对应的 `export_manifest.json` |

下面使用 PowerShell。工作台、导出器和汇总器在本仓库；负责模型判分的 jinyucn judger 在单独的 UltronBrowserAgent 仓库。

## 1. 运行一题，得到工作台批次

PR #13 合并前，请使用 PR 分支。新机器可以这样取得代码：

```powershell
git clone --branch feat/eval-align-ultron-export https://github.com/wuyuanpei/browser-use.git browser-use-ultron
Set-Location browser-use-ultron
```

以下命令从 Browser Use 仓库根目录执行。已有安装过本分支依赖的环境时，直接使用它的 Python。

```powershell
uv venv --python 3.12
uv pip install -e ".[benchmark]"
$Bu = (Resolve-Path .venv/Scripts/python.exe).Path
& $Bu -m browser_use.benchmark --port 8824 --artifacts artifacts/baselines
```

用仓库根目录的 `.env` 或启动参数 `--profile-env <本机配置文件>` 提供模型配置。调试配置读取 `PLANNER_API_KEY` 和 `TEXT_MODEL_API_KEY`，分别用于执行、工作台独立终验；Jev 模式另需 `TYPESAFE_API_KEY`。本机需要可用的 Chromium 或 Chrome；使用独立浏览器时可通过环境变量 `BROWSER_USE_EXECUTABLE_PATH` 指定可执行文件。要复用已登录的 Chrome，请先按[工作台 README 的连接步骤](README.md#复用正在运行的-chrome)完成接管。

打开 [本地基线测试台](http://127.0.0.1:8824/#baseline)，选择「BU 直接执行」或「Jev 隔离模式」。第一次建议在全部用例中搜索 **20**，运行该行的携程酒店查询，重复次数设为 **1**。批次结束后点「打开结果文件夹」。分组按钮会运行当前分组；正式对标用带 `ultron_case_id` 的 99 题。

**运行全量会执行真实站点操作。** 第 33 题会上传仓内 `eval.txt`，第 79、83 题会向题面收件人转发邮件，第 109 题会发布知乎提问。使用适合这些任务的评测账号。如需从 API 精确启动 99 题，可在服务运行时另开 PowerShell，确认执行模式后运行以下命令：

```powershell
$origin = 'http://127.0.0.1:8824'
$catalog = (Invoke-RestMethod "$origin/api/baseline").tasks
$ids = @($catalog | Where-Object { $_.ultron_case_id } | ForEach-Object { $_.id })
if ($ids.Count -ne 99) { throw "当前工作台的对标题数为 $($ids.Count)，请核对分支" }
$html = (Invoke-WebRequest "$origin/" -UseBasicParsing).Content
$token = [regex]::Match($html, '<meta name="demo-token" content="([^"]+)"').Groups[1].Value
$body = @{ task_ids=$ids; repeats=1; system1_provider='browser_use'; execution_mode='isolated'; model_profile='debug' }
Invoke-RestMethod "$origin/api/baseline/start" -Method Post -Headers @{ 'X-Demo-Token'=$token } -ContentType 'application/json' -Body ($body | ConvertTo-Json -Compress)
```

## 2. 把选中的运行导出成 prepared 格式（离线）

一个批次通常如下。复制到另一台机器时保留这一层级。示例中的 `20_xiaoyi_ctrip_hotels` 是 BU 的 `case_id`；导出后的目录名使用 Ultron ID，两者由题集映射。

```text
artifacts/baselines/<批次 ID>/
├── summary.json                      每次运行的执行时长、开始时间和 repeat
├── manifest.json                     本批执行题集版本与配置
└── 20_xiaoyi_ctrip_hotels/attempt-01/
    ├── trace.json                    必需；实际 goal、工作台 history、token 等
    ├── result.md                     Agent 最终回答；空或缺失表示没有最终答案
    ├── events.jsonl                  用于还原收尾步骤或最后被中断的动作
    └── jev_trace.jsonl               Jev 运行的选中目标标签等记录
```

在**第二个 PowerShell 窗口**回到同一仓库根目录。下面从一个已结束的批次生成输入清单，示例选择每道对标题的第一次运行。如果要采用其他 repeat，改筛选条件；同一题只选一个 attempt。多批次可以将选中的条目合并为同一个 JSON 数组。

```powershell
$Bu = (Resolve-Path .venv/Scripts/python.exe).Path
$Batch = (Resolve-Path (Read-Host '输入已有工作台批次目录')).Path
$Aligned = @(& $Bu -c "from browser_use.benchmark.tasks import TASKS; print('\n'.join(t['id'] for t in TASKS if t.get('ultron_case_id')))")
$Attempts = @(
    foreach ($row in (Get-Content "$Batch/summary.json" -Raw -Encoding utf8 | ConvertFrom-Json).attempts) {
        if ($row.repeat -ne 1 -or $row.task_id -notin $Aligned) { continue }
        $dir = Join-Path $Batch $row.id
        if (!(Test-Path (Join-Path $dir 'trace.json'))) { throw "请核实运行产物：$dir" }
        @{ case_id=$row.task_id; attempt_dir=$dir }
    }
)
if (!$Attempts.Count) { throw '本批没有选中的对标运行' }
$Work = Join-Path (Get-Location) ('artifacts/ultron-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
New-Item -ItemType Directory -Path $Work -ErrorAction Stop | Out-Null
$InputFile = Join-Path $Work 'attempts.json'
[IO.File]::WriteAllText($InputFile, (ConvertTo-Json -InputObject $Attempts -Depth 4), [Text.UTF8Encoding]::new($false))
$Prepared = Join-Path $Work 'prepared'
& $Bu -m browser_use.benchmark.ultron_export --attempts $InputFile --out $Prepared
```

如果单题跑在其他端口或另一台机器，导出时传运行当时的 `--origin`；第 33 题跨机器导出还应传原执行路径 `--eval-file`。这样规范题面中的 URL 和文件路径才能与真实运行匹配。

清单最小示例为 `[{"case_id":"20_xiaoyi_ctrip_hotels","attempt_dir":"D:/runs/batch/20_xiaoyi_ctrip_hotels/attempt-01"}]`。确认未执行的题可省略，或显式填写 `"attempt_dir": null`。导出器会为这些题生成占位。**只跑一题也会导出 99 个目录，单题试跑用来检查流程，全量报告的分母始终是 99。**

核验 `$Prepared/export_manifest.json` 的 `counts.real_traces`、`missing_placeholders`、`without_answer` 和每题的 `elapsed_source`。正式批次默认用当前题集题面（`catalog`），保留实际 `executed_goal`。执行时长应来自清单或匹配的执行记录；只有总耗时 `trace.elapsed_ms` 时记为未知。有可靠外部计时的输入条目可以显式提供 `execution_elapsed_ms` 或 `elapsed_s`。输入变动或目录已经判过分时，请选新的输出目录。

## 3. 用 jinyucn judger 生成每题的 judge.json（调用评审模型）

取得 [UltronBrowserAgent 仓库](https://gitcode.com/wz19991231/UltronBrowserAgent) 的 `jinyucn` 分支，本文对照的版本为 `22e57e92`。使用其中的 `evaluation/`，在评测器的 Python 环境安装其 `requirements.txt`。在该目录的 `config.yaml` 配好 Step 1 和双方约定的 Step 3 评委模型及凭据。对新跑批次，按**实际执行日期**核对该评测器工作副本里的 `query/context.txt`；Step 1 对全批使用这份上下文。保留约定的 `query/context_judge.txt` 判分规则。只读快照用于核验，有需要时在单独工作副本中配置。

在第 2 步的窗口继续执行，`$Prepared` 已是绝对路径：

```powershell
$Eval = (Resolve-Path (Read-Host '输入 judger 的 evaluation 目录')).Path
$JudgePy = (Resolve-Path (Read-Host '输入已安装 judger 依赖的 python.exe 路径')).Path
Push-Location $Eval
try {
    & $JudgePy -m judger.judge --agent prepared --query "$Prepared/query.json" --trace $Prepared --step 3 --config "$Eval/config.yaml"
    if ($LASTEXITCODE) { throw 'judger 运行失败，请检查该批评委日志' }
} finally { Pop-Location }
```

正式导出默认 `--criteria-mode none`。如果没有已有判据，该命令会先运行 Step 1，再执行 Step 3；历史导出已有 `query_analysis.json` 时会复用它。每个对标题目录都应有 `judge.json`。工作台的 `evaluation.json` 是独立终验，不能替代这一环。

## 4. 汇总 BU 成绩，或与 Ultron 并排比较（离线）

```powershell
& $Bu -m browser_use.benchmark.ultron_summary --bu $Prepared --out "$Work/report"
Get-Content "$Work/report/summary.md" -Encoding utf8 -TotalCount 30
```

如有 Ultron 已判分的历史目录，把上一条命令改为：

```powershell
$Ultron = (Resolve-Path (Read-Host '输入 Ultron 的 regroup_merge 或扁平结果目录')).Path
& $Bu -m browser_use.benchmark.ultron_summary --bu $Prepared --ultron $Ultron --out "$Work/comparison"
```

交付 `summary.md` 阅读，`summary.json` 用于逐题复核。主指标为 `(完全成功 + 部分成功) / 99`，执行耗时 **超过** 345 秒降为失败。缺少判分或出现 `judge_failure`，先补齐对应题号的判分；真实 BU 轨迹耗时未知，先核对批次和 repeat；正式汇总报告题面不一致，先检查输入批次、端口和第 33 题的原始路径。如果只想验证安装或先看报告，可在仓库根目录用已有 Ultron 数据运行下面的命令。这条路径不需要模型凭据、BU 批次或 judger。

```powershell
$Bu = (Resolve-Path .venv/Scripts/python.exe).Path
$Ultron = (Resolve-Path (Read-Host '输入 Ultron 已判分的 regroup_merge 目录')).Path
& $Bu -m browser_use.benchmark.ultron_summary --ultron $Ultron --out artifacts/ultron-baseline-report
```

11 月 27 日已归档的 99 题结果为 **80 完全成功、2 部分成功、17 失败，82/99 = 82.83%**。

历史 Phase 4 演练有专用入口：用 `--from-ours-cases <ours_cases.json> --ultron-trace <regroup_merge> --out <新目录>` 替换第 2 步的导出参数，再执行第 3、4 步。历史题面及判据日期差异记录在 manifest；该分数只用于回填核验。

## 统一入口（新版 judger）

使用含 judger/、context.txt、context_judge.txt 的 evaluation/judge 目录。已离线验证 UltronBrowserAgent evaluation 分支 71daa0ed。原分步入口仍可使用。

```powershell
# 只导出并按北京时间分组，不调用模型。每次使用新输出目录。
& $Bu -m browser_use.benchmark.ultron_evaluate --attempts $InputFile --eval-dir $Eval --out "$Work/staged"

# 以下命令会调用模型。复用已有导出，只评一个 Ultron ID。
& $Bu -m browser_use.benchmark.ultron_evaluate --prepared "$Work/staged/prepared" --ids 57_2_5 --eval-dir $Eval --judge-python $JudgePy --config "$Eval/config.yaml" --judge --out "$Work/review"
```

第一条也可直接加第二条的评委参数和 --judge 完成导出、评测和汇总。只处理有轨迹的题，要求 summary.json 中有对应 started_at、trace.json 中有 goal。--ids 支持多个 ID。verdicts.json 保留原判和 345 秒规则后的结果。仅完整 99 题且未指定 --ids 时生成正式 report，沿用原可比性检查。

- 配置使用 step1_llm 和两个 step3_*。密钥通过评测进程环境提供。--client 可指定可信的兼容流式 llm_client.py，输出上限由配置的 max_tokens 决定。复现原流式环境时显式设置为 16384。--policy-dir 可单独指定上下文文件所在目录。
- 每个执行日使用独立 query.json 和评分标准。context.txt 第一行按执行日期替换，context_judge.txt 原样保留。默认重新生成标准。追加 --reuse "$Work/review" 可复用上次同日、同题面、同上下文的标准，只跑 Step 3。旧判决不会复制。
- inputs.json 记录代码、输入和配置摘要，evidence.json 记录评分产物摘要。双评委沿用外部 judger 合并逻辑。缺判、解析失败或评委数异常时停止汇总。

# Browser Use 基线测试台

测试台复用 Jev Ultrafast 的页面、110 条基线、批次和归档逻辑。页面以本机 Jev 8810 版本为参考，其前端对应源树 `8306149942e03c2ca9c97de7f645f57d74b79fc5`。用例分组取该页面的目录快照。原文件许可见 `LICENSE`。

从 Browser Use 仓库根目录启动。

```powershell
uv venv --python 3.12
uv pip install -r pyproject.toml --extra benchmark
.venv\Scripts\python.exe -m browser_use.benchmark --port 8824
```

打开 http://127.0.0.1:8824/#baseline。自由任务和基线测试均由 Browser Use 执行。浏览器默认使用独立临时配置。批次保存在当前目录的 `artifacts/baselines`，可用 `--artifacts` 指定目录。

默认使用调试配置。Browser Use 从原来的 `PLANNER_*` 读取执行模型，独立终验从 `TEXT_MODEL_*` 读取模型。最终报告沿用原来的模型、服务和专用凭据，仅显式选择时用于当次运行。可用 `--profile-env` 读取已有的本机 Jev 配置，也可以在仓库的 `.env` 配置相同变量。若真实用例需要登录，可用 `BROWSER_USE_BENCHMARK_USER_DATA_DIR` 指定专用 Chrome 配置目录。

工作台启动 Jev 隔离模式默认启用 `aligned` 上下文、`smart` 智能截图（自动解析为 `extended` 候选管道）、`JEV_COST_PILOT=D`、`JEV_WAVE4_COLLECTION=1`、`JEV_SKILLS=1`、`JEV_FINISH_ANSWER=1`，且操作和目标置信门限默认均为 `0`（不拦截）。如需恢复历史 `0.8` 门限或回退 `legacy` 上下文，可在启动时显式传入参数或环境变量（如 `--jev-min-operation-probability 0.8 --jev-min-target-probability 0.8`、`BROWSER_USE_BENCHMARK_JEV_CONTEXT_MODE=legacy`、`JEV_WAVE4_COLLECTION=0`、`JEV_SKILLS=0`、`JEV_FINISH_ANSWER=0`）。模型弃权与提交检查仍参与执行判断。基线批次的 `manifest.json` 会记录实际门限与开关状态。

```powershell
.venv\Scripts\python.exe -m browser_use.benchmark --jev-min-operation-probability 0.8 --jev-min-target-probability 0.8
```

每条基线用例的执行上限默认是 345 秒。用 `--run-timeout 900` 可以提高诊断运行的执行预算，批次的 `manifest.json` 将实际预算写入 `limits.seconds`。评分仍使用 345 秒，报表中的 `within_time_limit` 按本次执行预算计算，`within_scoring_limit` 按 `scoring_seconds` 计算。

计时从用例启动开始，包含浏览器准备、首次导航和生成答复。Jev Planner 会看到剩余时间，进入最后 60 秒时开始收尾。答复辅助模型耗尽剩余时间时，保留 Planner 已给出的结论和证据缺口。执行结束后的独立终验单独计时。

`RunSettings.llm_timeout_seconds` 可指定规划器和 Jev 文本、摘要助手的单次等待上限，默认取运行预算，未配置运行预算时取 345 秒。批次记录在 `limits.llm_timeout_seconds`。规划器 HTTP 客户端默认沿用该值，可通过 `PLANNER_TIMEOUT_SECONDS` 单独覆盖。答案助手的等待上限仍为 120 秒。

每个批次的 manifest 记录启动时和批次开始时的源码摘要、Git 状态、Chrome 版本及可读取的实际启动参数。源码摘要不一致时，工作台和报告会提示重启。

要合并多个窗口的模型调用，将包含各批次的目录传给离线工具，并选择新的输出目录。

```powershell
uv run python -m browser_use.benchmark.timeline <archive-dir> --output-dir <analysis-dir>
```

`timeline.csv` 按请求列出在途数，`timeline-minute.csv` 按分钟汇总并标出验收 429 的时间。完成时间缺失的请求保留为 `unmatched_start`，在途数按已配对的区间计算。基线 summary 的 LLM 时间占比以执行阶段为分母，独立验收的耗时在 Verify 列单独显示。

用已归档的 attempt 生成 System1 决策台账。可在一次命令中传入多个 attempt。

```powershell
uv run python -m browser_use.benchmark.ledger <attempt-dir> --output <decision-ledger.csv>
```

每行对应一次 System1 决策。输出保留证据行号，并留出候选覆盖、选择正确性和归因三列供标注。

## 复用正在运行的 Chrome

在 Chrome 打开 `chrome://inspect/#remote-debugging` 并开启远程调试。`DevToolsActivePort` 位于 Chrome 用户数据目录，可在 `chrome://version` 查看 `Profile Path` 并取其上一级目录。启动测试台时用 `--chrome-active-port-file` 传入该文件，或配置 `BROWSER_USE_BENCHMARK_CHROME_ACTIVE_PORT_FILE`。

```powershell
.venv\Scripts\python.exe -m browser_use.benchmark --port 8824 --chrome-active-port-file 'C:\path\to\Chrome User Data\DevToolsActivePort'
```

另开一个 PowerShell 窗口查询连接页。

```powershell
$origin = 'http://127.0.0.1:8824'
(Invoke-RestMethod "$origin/api/state").chrome_attachment.anchor_url
```

在要复用登录态的 Chrome 资料中打开上一步返回的链接。页面加载完成后发起连接，并在 Chrome 弹窗中批准。返回 `connected = True` 后可从测试台运行自由任务和基线。

```powershell
$html = (Invoke-WebRequest -UseBasicParsing "$origin/").Content
$token = [regex]::Match($html, '<meta name="demo-token" content="([^"]+)"').Groups[1].Value
$headers = @{ 'X-Demo-Token' = $token }
(Invoke-RestMethod "$origin/api/chrome/connect" -Method Post -Headers $headers -ContentType 'application/json' -Body '{}').chrome_attachment
```

每个用例创建自己的测试标签，连续用例共用已批准的连接。批次会记录 `browser_mode=attached_chrome`。批次结束后可以用相同的 POST 请求调用 `/api/chrome/disconnect`。连接断开后重新从 `/api/state` 获取链接，再按相同步骤连接。

## 运行记录

`engine.py` 管理 Browser Use 会话和运行事件。`tasks.py` 准备用例并从浏览器采集验收证据，`baseline.py` 保存批次、截图和 trace，`evaluation.py` 根据冻结的证据独立终验。历史归档里的 Planner、重规划和资料库由原版界面从 trace 回放。

可运行 `python -m browser_use.benchmark.reevaluate ATTEMPT_FOLDER` 复评历史归档。加上 `--prepare-only --output CONTEXT.json` 可以单独导出评估输入。

公开用例 79、83 和 91 使用测试邮箱或测试收货信息。实际跑这三条用例时，可以将用例数据替换为专用测试账号的值。

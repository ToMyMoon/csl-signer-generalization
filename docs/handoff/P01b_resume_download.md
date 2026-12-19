# P01b：排查 HTTP 403 并继续完成 M1

本任务接续 P01。先读 `docs/handoff/P01_protocol_and_data.md` 和 `docs/handoff/reports/P01_report.md`。P01 里已经固定的人员角色、V1/V2 词表、哈希顺序、下载计划和失败日志全部保留，不得重新计算或覆盖。

## 1. 已知线索

P01 下载时三次 Range 请求都返回 HTTP 403。失败日志的调用栈显示，脚本跑在 `%USERPROFILE%\.cache\codex-runtimes\...\python` 下，而不是项目要求的 `.\.venv\Scripts\python.exe`。

2026-11-11 用同一个读取器、同一个 `ndownloader.figshare.com` 入口下载成功过。所以最可能的原因是**当前执行环境的网络沙箱或代理拦截了请求**，而不是 Figshare 拒绝访问。这只是推测，需要先验证。

## 2. 第一步：诊断（只发一次小请求）

用项目虚拟环境运行下面的命令。它只读取 16 个字节：

```powershell
.\.venv\Scripts\python.exe -c "import urllib.request as u; r=u.urlopen(u.Request('https://ndownloader.figshare.com/files/53410652', headers={'Range':'bytes=0-15','Accept-Encoding':'identity'}), timeout=45); print(r.status, r.headers.get('Content-Range'))"
```

根据结果处理：

- **返回 `206 bytes 0-15/1872346523`**：说明网络正常，问题出在 P01 的执行环境。之后所有命令都用 `.venv` 的 Python，并在允许联网的模式下运行，然后进入第 3 节。
- **在你的环境里仍然 403 或网络错误**：说明是你的沙箱没有联网权限。停止，并请用户批准联网，或请用户在自己的 PowerShell 里运行这条命令，把输出告诉你。
- **用户在自己的 PowerShell 里也是 403**：说明是 Figshare 端拒绝访问。停止，写报告。不要更换下载地址、伪装请求头或使用镜像来绕过拒绝。之后由用户在浏览器里手动下载 ZIP，再另行安排读取本地 ZIP 的任务。

## 3. 网络正常后继续

继续完成 P01 的步骤 3–6，要求和验收标准不变：

- 所有新的运行记录写入新目录，例如 `outputs/protocol_v1_20261130_run2/`，不覆盖第一次的失败记录。
- 下载前确认本地 `article_v3.json` 的散列与冻结计划一致（脚本已有这项检查）。
- test 人员 Participant_06、Participant_07 只做自动校验和汇总统计，不生成任何审核图、拼图或 GIF。关键点提取时关闭所有可视化，test 的质量统计只出汇总数字。
- 重新遇到 P01 第 4 节的停止条件时，仍然停止并报告。

## 4. 报告

写入 `docs/handoff/reports/P01b_report.md`，格式与 P01 报告第 5 节相同。另外写清楚三件事：

1. 诊断命令的实际输出，以及 403 的原因结论。
2. 本次实际使用的 Python 解释器路径。
3. 最终的 V1/V2 train/val/test 序列数和帧数。

M1 全部验收通过后，才把 roadmap 中的 M1 标为完成。

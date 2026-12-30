---
name: baidu-netdisk
description: "Cloud drives (百度网盘 pan.baidu.com, 夸克网盘, 坚果云) — upload a file into a folder, create folders, share a file and return the link and 提取码, read or create notes."
metadata:
  kind: site
  version: "3"
  status: verified
  sites: "pan.baidu.com, *.pan.baidu.com, pan.quark.cn, *.jianguoyun.com"
  keywords: "百度网盘, 网盘, 云盘, 夸克网盘, 坚果云, netdisk"
---

# 网盘

A file list or toolbar = logged in. Only a login form = not logged in → agent_request_takeover. A VISIBLE banner such as 账号封禁 / 违规 / 无法使用 → report that text and stop (the same words inside a hidden element prove nothing).

- 百度网盘 main view: `https://pan.baidu.com/disk/main`. Files are usually in the root 全部文件.
- Never click a file's name or row to act on it — that opens a preview (the URL turns into `docview` / `#/doc/`). If that happened, go back to the main view.
- For notes, search 全部文件 across the drive with the plain keyword and cover any separate notes area. An .xlsx is a spreadsheet and 新建笔记 creates a note. Report 数据不足 only if the task allows it, the search covers the requested scope, results show a stable empty state, total or end, every candidate is excluded by type or content, and no loading, next page or unchecked entry remains.

## Share a file (link and 提取码)
- Share: hover the file row (browser_hover) to reveal its 分享 / 下载 / 移动 bar, or tick its checkbox, then click 分享. Set an expiry or 提取码 only if the task asks. In the dialog click 复制链接 exactly once — not 确定. The result line reads `链接：<url> 提取码：<code>`; only a `https://pan.baidu.com/s/…` (or `https://pan.quark.cn/s/…`) URL is the share link. Report link and code together.

## Upload a file into a folder
- Upload: enter the target folder first (create it with 新建文件夹 if missing), then use browser_upload on the 上传 control; if a menu opens choose 上传文件. Wait until the file name appears in the list before reporting success.

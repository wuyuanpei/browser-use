---
name: huawei-career
description: "Huawei Careers (华为招聘): login state, personal center, resume completeness and resume fields (read only)."
metadata:
  kind: site
  version: "1"
  status: verified
  sites: "career.huawei.com, *.huawei.com"
  keywords: "华为招聘, huawei career, huawei recruitment, huawei uniportal"
---

# 华为招聘

- Login state: check the top right of the current page: 登录 = not logged in; an account name = logged in.
- Login: click 登录 once, take a snapshot; when the Uniportal login page is shown call agent_request_takeover("请登录华为招聘后交回"). Never fill or read account, password or codes. Afterwards check the account name again.
- Personal center: hover the account name, take a snapshot, click 个人中心. Never click 退出.
- No resume (尚未创建简历/创建简历): do not click 创建简历; request takeover for the user to create it; if still missing afterwards finish as blocked.
- Completeness: read 简历解析, 基本信息, 求职工作地意向 without editing. Missing parse result, empty required fields or "未完成" means incomplete: note all missing items, then request takeover to complete them.
- Collect fields (only when complete): visit 基本信息 (and its sub-sections), 教育经历, 工作经历, 其他信息 using navigation/expand/scroll only. Record field labels and whether they are required (*), never values. Do not fill, upload, save, submit or delete.
- Final answer: group as 分区 / 子分区 / 字段 / 必填; mention conditional fields that are not shown.

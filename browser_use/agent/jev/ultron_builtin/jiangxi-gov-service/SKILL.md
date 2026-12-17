---
name: jiangxi-gov-service
description: "Jiangxi Government Services (江西政务服务网): residence permit application forms, safe stop before submission."
metadata:
  kind: site
  version: "1"
  status: verified
  sites: "jxzwfww.gov.cn, *.jxzwfww.gov.cn"
  keywords: "江西政务服务, 江西省政务服务网, jxzwfww, 居住证"
---

# 江西政务服务网

- Form fields: confirm the label–field pairing with a screenshot (mark_refs on the fields) before filling; do not fill forms from text alone.
- Fields filled from police records (e.g. 姓名) cannot be edited and have no ref; skip them and report it. 姓名 must never be changed.
- Distinguish 下一步 (enter the form) from 提交申请/确认提交 (final submission). Never submit unless the user explicitly asked.
- "如有材料选项": only visible, interactive checkboxes/radios/selects clearly tied to a material label count. If none are visible, skip the condition; do not scroll, upload or go to later stages to look for them.

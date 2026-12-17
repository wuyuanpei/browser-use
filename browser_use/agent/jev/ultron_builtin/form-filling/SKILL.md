---
name: form-filling
description: "Fill in web forms with several fields, check boxes, radio buttons and uploads, and submit only when asked."
metadata:
  kind: flow
  version: "1"
  status: verified
  keywords: "填写, 表单, 申请, 报名, 注册, 提交, form, fill in, apply, register"
---

# Filling forms

1. Take a snapshot and map every requested value to a field ref by its label. Labels are shown in quotes in the outline; if a label is unclear, use browser_read on the field or a screenshot with mark_refs. A long form continues below the viewport in a folded "▸ [sN]" line — list it with browser_snapshot({"ref": "sN"}) to get those fields and their refs too.
2. Fill simple text fields together with browser_act (fill steps), then handle selects, radio buttons, check boxes and date pickers one by one.
3. Check boxes / radios: read the state in the outline (checked/unchecked) before clicking; clicking a checked box unchecks it.
4. Fields that are read-only or pre-filled by the site cannot be changed; do not try other tricks, report them in the answer.
5. Verify before you submit: compare every field value with the request. A plain snapshot only lists the viewport, so for a form longer than one screen use browser_snapshot({"full_page": true}); for a single value, browser_snapshot({"query": "<the value>"}) confirms it is on the page.
6. Only click 提交/确认提交/支付 when the user explicitly asked to submit. If the task says to stop before submitting, finish without clicking it.

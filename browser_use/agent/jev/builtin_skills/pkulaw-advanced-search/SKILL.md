---
name: pkulaw-advanced-search
description: "PKULaw (北大法宝): advanced search conditions, logical relations, 效力位阶 cascader."
metadata:
  kind: site
  version: "1"
  status: verified
  sites: "pkulaw.com, *.pkulaw.com"
  keywords: "pkulaw, 北大法宝"
---

# 北大法宝 advanced search

- Each condition row: left text input + relation dropdown (并且/或者/不含) + right multi-word input ("最多3个词语，用空格分词"). Never type 并且/或者 into a text input; choose it in the dropdown.
- Example "标题填数据合规并且隐私保护 个人信息 网络安全": left 标题 = 数据合规, relation = 并且, right input = "隐私保护 个人信息 网络安全" (keep the spaces).
- 效力位阶 cascader: checking a first-level item checks all its children. To keep only some children, UNCHECK the unwanted ones instead of clicking the wanted one (that would uncheck it). Confirm with the 已选(N/25) counter.

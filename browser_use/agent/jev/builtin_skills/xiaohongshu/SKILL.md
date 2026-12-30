---
name: xiaohongshu
description: "Xiaohongshu / RedNote (小红书) — search notes with time filters and sorting, read a note's body / images / comments, like and favourite, counts, creation topics in the creator platform."
metadata:
  kind: site
  version: "8"
  status: verified
  sites: "xiaohongshu.com, *.xiaohongshu.com"
  keywords: "xiaohongshu, 小红书, rednote"
---

# 小红书

A 扫码登录 wall blocks searching and reading → agent_request_takeover.

## Search notes, time range and sorting
- Prefer the search box over category tags unless the user asked for a tag.
- Time range and sorting: click the visible time range or sort option (最新 / 最多点赞 / 最多评论 / 最多收藏) under 筛选. If hidden, delegate opening 筛选 via an offered CLICK and recheck visible options. If unavailable, report the filter as unverified. 近一周 / 7天 = 一周内 and 近半年 / 6个月 = 半年内. The 综合 tab differs from the 综合 sort option. Recheck the time filter after each new search or sort change. Reapply it if lost.
- For an open-ended question, a visibly labelled 点点 AI answer may be used, attributed as 小红书点点 AI 总结. For requested notes or creation topics, use the corresponding site entries.

## Open and read a note (link, overlay, comments)
- A note's link is `…/explore/<noteId>?xsec_token=…` — copy it as is; a URL rebuilt without its `xsec_token` does not open.
- Copy links ending in `...<7hex>` unchanged. The system restores the full URL including xsec_token. Prefer cards with visible substantive text. A play-s marker alone cannot rule a note out.
- A note opens over the results. Read it in the overlay, then dismiss the overlay to open another note from the list.
- Comments on a note are in a scrollable panel: scroll that panel's ref, not the window.

## Like, favourite, comment
- The interaction row under a note is, left to right: 点赞 (heart), 收藏 (star), 评论 (bubble). The like control shows a bare number or 点赞; do not search for it by a number or by 赞.

## Creator platform and creation topics
- Open the creator platform from 发布 in the left sidebar. 笔记灵感 lists creation topics by category, with participation and view counts.

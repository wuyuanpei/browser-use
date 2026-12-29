---
name: collect-long-list
description: "Collect matching items across feeds, lists or paginated results, including small counts that require searching multiple pages."
metadata:
  kind: flow
  version: "4"
  status: verified
  keywords: "收集, 列表, 前10, 前20, 所有, 全部, 评论, 搜索结果, scroll, collect, list, all items"
---

# Collecting many items

1. Count distinct items that meet the requested source, time and field requirements. Titles and links suffice when those are the requested fields. When the task asks for content, collect the requested details from each source.
2. Read each visible batch in <browser_state> and <viewport>. For evidence needed across pages, use System1 COLLECT when offered. A saved batch covers only the current view.
3. After each batch, save valid items, source links/IDs, requested fields and actual evidence with agent_note, plus visited pages and missing fields. Notes are kept even when old page outputs are dropped; deduplicate items across pages and searches.
4. Scroll the list or comment panel itself. Read the next batch and skip items already noted.
5. If scroll returns no_change or the same items appear twice, inspect the list for 加载更多/展开/下一页 or numbered-page controls and continue there. Confirm terminal/no-more-results evidence for the requested scope before claiming it is exhausted; one unchanged scroll or keyword's first page is insufficient.
6. Stop as soon as the valid count reaches the requested count. In agent_finish include the requested content and fields for every item. When short, continue accessible candidates; only use an allowed shortage/no-data fallback when its premise is supported. If blocked or out of budget, report partial results and the unchecked scope rather than claiming no more items exist.

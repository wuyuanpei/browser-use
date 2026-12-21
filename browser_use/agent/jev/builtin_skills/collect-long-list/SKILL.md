---
name: collect-long-list
description: "Collect matching items across feeds, lists or paginated results, including small counts that require searching multiple pages."
metadata:
  kind: flow
  version: "3"
  status: verified
  keywords: "收集, 列表, 前10, 前20, 所有, 全部, 评论, 搜索结果, scroll, collect, list, all items"
---

# Collecting many items

1. Count distinct items that meet the requested source, time and field requirements. Titles and links suffice when those are the requested fields. When the task asks for content, collect the requested details from each source.
2. Read in bulk: browser_read({"page_text": true}) returns the currently loaded document text (continue with "offset"); use browser_snapshot({"full_page": true}) when you also need each item's link or controls. Neither full_page nor a page_text completion marker proves the result list is exhausted.
3. After each batch, save valid items, source links/IDs, requested fields and actual evidence with agent_note, plus visited pages and missing fields. Notes are kept even when old page outputs are dropped; deduplicate items across pages and searches.
4. Scroll the container that holds the list (use its ref; comment panels are often a scrollable element, not the window). After scrolling, extract again (or take a snapshot — the new viewport is listed in full); skip items already noted.
5. If scroll returns no_change or the same items appear twice, inspect the list for 加载更多/展开/下一页 or numbered-page controls and continue there. Confirm terminal/no-more-results evidence for the requested scope before claiming it is exhausted; one unchanged scroll or keyword's first page is insufficient.
6. Stop as soon as the valid count reaches the requested count. In agent_finish include the requested content and fields for every item. When short, continue accessible candidates; only use an allowed shortage/no-data fallback when its premise is supported. If blocked or out of budget, report partial results and the unchecked scope rather than claiming no more items exist.

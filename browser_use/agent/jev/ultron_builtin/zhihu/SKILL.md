---
name: zhihu
description: "Zhihu (知乎) — 热榜 hot topics, searching answers (读书推荐, 创业经验 …), reading a question's answers, columns, following lists, publishing a 想法 with topic / poll, writing an article draft, profile and account settings."
metadata:
  kind: site
  version: "2"
  status: verified
  sites: "zhihu.com, *.zhihu.com"
  keywords: "zhihu, 知乎"
---

# 知乎

A signin / login URL, or 扫码登录 with no 创作 button, is a login wall. A login popup over readable content can simply be closed.

## 热榜 (hot list)
- 热榜: `https://www.zhihu.com/hot`. It is real-time, so it covers "最近24小时". Take title, link and the short text of each row; write the one-line summary from that row.

## Search answers
- Search answers with `https://www.zhihu.com/search?type=content&q=<keyword>`; useful extra params: `vertical=answer`, `sort=upvoted_count` (most upvoted), `time_interval=half_a_year` (近半年). Other sort / time parameter names do not work.
```macro
{"name": "zhihu.search", "description": "Open Zhihu search results for a keyword; optionally answers only, most upvoted first, last half year only.", "url": "https://www.zhihu.com/search?type=content&q={keyword}[&vertical={vertical}][&sort={sort}][&time_interval={time_interval}]", "params": [{"name": "keyword", "description": "search keyword"}, {"name": "vertical", "description": "answer = answers only", "required": false, "values": ["answer"]}, {"name": "sort", "description": "upvoted_count = most upvoted first", "required": false, "values": ["upvoted_count"]}, {"name": "time_interval", "description": "half_a_year = last half year (近半年)", "required": false, "values": ["half_a_year"]}], "expect": {"url": "zhihu.com/search"}}
```

## Post a 想法 (idea, poll, topic)
- 想法: click 创作 at the top once, then 写想法 in its menu (not 提问题 / 写文章). A poll is behind the bar-chart icon → 投票. Add a topic from the composer's own topic control, not from a hashtag in the feed below.

## Write an article (editor, links, tables)
- Article: `https://zhuanlan.zhihu.com/write`. The body is a Draft.js editor — click into it and write with browser_fill format "rich" once; do not clear and retype. "X加粗斜体" means only the literal X gets the style. A draft task never clicks 发布.
- Article links and tables: the editor drops `<a href>` from written HTML (the text stays, the link is gone), so add a link afterwards with the toolbar's 链接 button (select the text first; the dialog asks for text and address). A table comes from the toolbar's 表格 button (rows, columns, 插入); then browser_fill each cell by the ref it appeared with. Do both after the one rich fill, and from then on never browser_fill the whole body again — that wipes the link and the table.

## Edit the profile and account settings
- Profile: `https://www.zhihu.com/people/edit`; account settings: `https://www.zhihu.com/settings/account`.
- Profile fields (性别, 一句话介绍, 居住地, 所在行业, 职业经历 …) open one at a time, each with its own 保存 / 取消. When the task says not to save or submit, that per-field 保存 counts too: fill the field and leave it unsaved. 居住地 is an autocomplete box: after typing, browser_wait once and take browser_snapshot for its suggestion list, then click the option that is exactly the place; never press Enter in it — Enter takes the first suggestion (typing 上海 then Enter gave 上海美食).

## Read comments
- Comments: a question's 「N 条评论」 opens a dialog over the page; an answer's 「N 条评论」 expands under the answer and its open panel covers the buttons below it. Read the comments in one go — browser_read the "newContent" ref the click's effect names, or browser_read({"page_text": true}) — instead of reading them element by element. Then close the dialog with its 关闭 button, or collapse the panel with 收起评论, before opening the next one. Only the first 10–20 comments load at first; scroll the panel for more when the task needs them.

## Following list and asking a question
- Following list: open the user's page from the avatar, then 关注了 N.
- Asking a question fails if the account already asked the same one; then finish and tell the user.

---
name: weibo
description: "Weibo (微博) — posts from followed accounts by topic (AI, 股市, 旅行, 明星 …), keyword search in a time range, 热搜 trending topics, a user's posts and profile, like / favourite toggles, posting with topics, settings."
metadata:
  kind: site
  version: "5"
  status: verified
  sites: "weibo.com, *.weibo.com, s.weibo.com"
  keywords: "weibo, 微博"
---

# 微博

Read tasks never like, comment, repost, follow or publish. A login / captcha / access wall is reported as that wall — not as 数据不足.
- Limit blocks to the observed path, operation and login state. For public reads, try https://s.weibo.com/top/summary for 热搜 or https://m.weibo.cn for the same public content. Respect authentication and verification requirements.

## Posts in a time range or only from followed accounts
Without a requested period, use the weibo.search macro to keep the source unrestricted by time. When the task specifies a period, use weibo.advanced_search with both start and end. Omit followed for a public search. If skill_run is unavailable, browser_navigate to `https://s.weibo.com/weibo?q=<URL-encoded keyword>&suball=1&Refer=g`. Append `&atten=1` for followed accounts and `&timescope=custom:<YYYY-MM-DD>:<YYYY-MM-DD>` for a requested period.
- For posts from followed accounts about a topic, search a relevant topic keyword with followed=1. If results are sparse, try related wording or inspect relevant followed profiles. When the task names an author, use that profile; for a list of accounts, use 关注.
- Read result cards in bulk.
- After changing a keyword, check the new query and filters against the URL and visible results before collecting.
- A post's link is its timestamp link `https://weibo.com/<uid>/<postid>`. A `s.weibo.com/weibo?q=` URL is never a post link.
- Keep a card only if author, requested content and the real post URL are readable and the topic is the MAIN subject (a passing mention does not count). When a period is requested, also read the date and confirm it is inside that period; do not infer a missing date.
- When more matches are needed, follow the visible 下一页 or numbered pages and preserve the search filters.
```macro
{"name": "weibo.search", "description": "Open Weibo keyword search without a date restriction, optionally only from followed accounts. Use when the user gives no date range.", "url": "https://s.weibo.com/weibo?q={keyword}[&atten={followed}]&suball=1&Refer=g", "params": [{"name": "keyword", "description": "search keyword"}, {"name": "followed", "description": "1 = only accounts the user follows, 0 = everyone", "required": false, "values": ["0", "1"]}], "expect": {"url": "s.weibo.com/weibo"}}
```
```macro
{"name": "weibo.advanced_search", "description": "Open Weibo keyword search in a user-requested date range, optionally only from accounts the user follows.", "url": "https://s.weibo.com/weibo?q={keyword}[&atten={followed}]&suball=1&timescope=custom:{start}:{end}&Refer=g", "params": [{"name": "keyword", "description": "search keyword"}, {"name": "followed", "description": "1 = only accounts the user follows, 0 = everyone", "required": false, "values": ["0", "1"]}, {"name": "start", "description": "first requested day, YYYY-MM-DD"}, {"name": "end", "description": "last requested day, YYYY-MM-DD"}], "expect": {"url": "s.weibo.com/weibo"}}
```

## 热搜榜 (trending topics)
- 热搜榜 is real-time, so it satisfies any "最近24小时 / 今天" window — do not filter by date. For each topic open it and summarise from the 导语： paragraph, else from the first post's text.

## A user's profile, posts and following list
- Users someone follows: open the profile from the avatar at the top, then click xx关注.
- Expand the profile details (展开 / 更多资料) and check the requested fields before treating them as missing.
- 首页 is the recommendation feed; a user's 主页 opens from their avatar.

## Favourite / report a post
- Favourite / report a post: the V-shaped arrow at the top right of the post. Its menu (收藏 / 取消收藏 / 举报) often opens a moment after the click, so the click can come back as no_change: take browser_snapshot before clicking the arrow again — a second click closes the menu. After 收藏 the same menu offers 取消收藏.

## Posting, commenting and topic tags
- Posting or commenting: after filling the text click the send control; it may be below the fold.
- Topic tags: type #, pick from the list; or type the full `#话题#`.

## Account settings
- Account settings: hover the settings icon at the top right.

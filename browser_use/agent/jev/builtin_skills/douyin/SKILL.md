---
name: douyin
description: "Douyin (抖音) — 热榜 trending, searching videos and users, reading a video's title / author / likes / comments, like, comment, favourite, danmaku."
metadata:
  kind: site
  version: "5"
  status: verified
  sites: "douyin.com, *.douyin.com"
  keywords: "抖音, douyin, tiktok"
---

# 抖音

Heavy client-side app with a login / anti-bot wall. Navigate straight to the page the task needs instead of going through the home page; if only a 登录 / 扫码登录 wall shows, use agent_request_takeover.

## 热榜 and search results
- 热榜: `https://www.douyin.com/hot`. It is the live trending window — do not invent a publication time for its entries. Return each entry's full link as shown, do not rebuild it from a title or id.
- Read results in <browser_state> and <viewport>. The body may mix background navigation and unrelated recommended videos into /hot or an open topic. For a summary, open each requested topic and verify its own detail text. Use System1 COLLECT only on matching visible details. A headline, ranking or background feed cannot support a summary. Scroll within the results container when needed.

## On a video page: like, comment, favourite, 弹幕
- On a video page: the input below the player sends 弹幕 (not a comment); the heart on the right likes; the bubble opens comments; the star favourites; the arrow shares. These icons have no text — use browser_screenshot with mark_refs to tell them apart.
- Like then unlike is two clicks on the same control; if two further clicks do not change the count, stop and report it.

## My own posts
- My own latest post: open my profile and skip entries whose text starts with 置顶.
- For the first published / earliest post (第一条发布、最早发布), verify publication dates rather than treating
  the first visible card as the answer. Use oldest-first ordering if available; otherwise inspect earlier posts
  until the end of my own post list. Pinned position and visible list order do not prove publication order.
  Bind the date to the same post's title and URL/modal_id: the feed can preload an adjacent post, whose date
  must not be used as the date of the current post.
  If you cannot establish which post is earliest, report that limitation instead of liking a guessed target.

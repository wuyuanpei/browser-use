---
name: sina-mail
description: "Sina Mail (新浪邮箱, mail.sina.com.cn) — compose, reply, schedule or save as draft with rich text body, font size and links; forward; star a mail; read the 已发送 folder."
metadata:
  kind: site
  version: "4"
  status: verified
  sites: "mail.sina.com.cn, *.sina.com.cn, sina.com, *.sina.cn"
  keywords: "新浪邮箱, sina mail, 新浪"
---

# 新浪邮箱

Enter only through `https://mail.sina.com.cn/`; when logged in it redirects to the classic webmail. Logged in = 写信 / 收件夹 / [退出] plus the account address. Only an account / password / QR form with no mail at all is a login wall. If the page shows just 页面正在加载中 wait and look again; never click 基本版.

- It is an old hash-route page: the URL does not change, every action re-renders the list. Refs from before an action may be gone — if one is stale, take a fresh snapshot rather than retrying it.

Use the mail skill for addressing, reading and forwarding messages. For formatted bodies, see rich-text-editor.

## Compose, reply and send
- Reply: the inbox is full of 回复：… / 转发：… subject prefixes and a 快速回复给 input; none of those is the reply button. Use the toolbar button whose text is exactly 回复.
- The body is a same-origin iframe editor: browser_fill with format "rich"; large font 特大 = `font-size:24pt` (other 字号 names → pt/px: see rich-text-editor).
- Font size menu opens on hover: browser_hover the 字号 button, then click the size. Clicking the button does not open it.
- 新浪 labels the link dialog 插入/删除链接 or 插入链接. It accepts the display text and destination separately.
- 发送 can open a 确定 / 继续发送 dialog for an empty subject. 您的邮件已发送 confirms immediate delivery; use the scheduled time/confirmation for 定时发送. 存草稿 saves the draft.

## Star a mail
- Star: the text 星标邮件 names BOTH the left folder and a row's star icon. Click the star of the specific row by its ref, never by text. The folder list and its counter lag behind; the row's own icon is the truth.
